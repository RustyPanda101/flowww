"""Model definition.

Ported verbatim in behaviour from the original notebook (commit ``5c6674b``).
The topology is deliberately unchanged from the trained baseline:

    shared encoder -> cost volume -> cost-volume encoder
                   -> ConvGRU iterative refinement
                   -> multi-scale decoder with img1 skips

Everything added since is opt-in and default-off, so the baseline and every
trained run (S0 to C3) are reproduced exactly:

* ``norm`` selects the encoder normalisation layer (experiment E6), and
  ``loop_norm`` / ``decoder_norm`` the in-loop cost-volume encoder's and the
  decoder's (v0.9). ``none`` removes the layer.
* ``forward`` can additionally return the per-iteration coarse flows, which the
  sequence loss needs (experiment E2). The returned three-scale tuple is
  unchanged, so existing consumers are unaffected.
* ``residual_flow`` makes each output the enlarged running flow plus a decoder
  correction, detaches the running flow at the start of every iteration and
  keeps it in fp32. Off, the model is unchanged.
* ``corr_mode="full_f1"`` correlates full-detail f1 with an antialiased,
  re-normalised f2 at every pyramid level (v0.9).
* ``joint_encoder`` encodes both frames in one call, so BatchNorm normalises
  them with the same statistics in training. Eval outputs do not change.
* ``init_mode="global16"`` (or ``"global8"``) starts the loop from a global match at 1/16 (1/8) scale
  instead of zero flow (v0.9).
* ``fb_occlusion`` runs the loop in both directions and gives the GRU a
  forward-backward consistency map (v0.9).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import in_bounds_mask, resize_flow, warp

NORMS = ("batch", "instance", "group", "none")
CORR_MODES = ("legacy", "full_f1")
INIT_MODES = ("zero", "global16", "global8")
CONF_CHANNELS = 3  # GlobalInit.confidence
FB_CHANNELS = 3  # occlusion score, leaves the frame, check available


def _norm_layer(kind: str, ch: int) -> nn.Module:
    """Build a normalisation layer by name.

    ``batch`` reproduces the trained baseline. ``instance`` matches RAFT's
    feature encoder: because the encoder is applied separately to each frame,
    BatchNorm normalises the two frames with different batch statistics before
    they are correlated, which InstanceNorm avoids. ``none`` is RAFT's update
    block, which has no normalisation.
    """
    if kind == "batch":
        return nn.BatchNorm2d(ch)
    if kind == "instance":
        return nn.InstanceNorm2d(ch, affine=True)
    if kind == "group":
        return nn.GroupNorm(min(8, ch), ch)
    if kind == "none":
        return nn.Identity()
    raise ValueError(f"unknown norm {kind!r}; expected one of {NORMS}")


def _bias(norm: str) -> bool:
    """A conv needs its own bias only when no normalisation layer follows it."""
    return norm == "none"


class ResidualBlock(nn.Module):
    """3x3 Conv-Norm-ReLU-Conv-Norm with an identity skip, then ReLU."""

    def __init__(self, ch: int, norm: str = "batch"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=_bias(norm)), _norm_layer(norm, ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1, bias=_bias(norm)), _norm_layer(norm, ch),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu(self.net(x) + x)


class Encoder(nn.Module):
    """Shared feature encoder. Output stride 4.

    Returns:
        ``f``  coarse features ``[B, 2*base_ch, H/4, W/4]``
        ``s2`` skip            ``[B, base_ch,   H/4, W/4]``
        ``s1`` skip            ``[B, base_ch,   H/2, W/2]``
    """

    def __init__(self, in_ch: int = 3, base_ch: int = 64, norm: str = "batch"):
        super().__init__()

        def layer(inc, outc, stride, k):
            return nn.Sequential(
                nn.Conv2d(inc, outc, k, stride=stride, padding=k // 2, bias=_bias(norm)),
                _norm_layer(norm, outc),
                nn.ReLU(inplace=True),
            )

        self.block1 = layer(in_ch, base_ch, stride=2, k=7)        # -> H/2
        self.block2 = layer(base_ch, base_ch, stride=2, k=5)      # -> H/4
        self.block3 = layer(base_ch, base_ch * 2, stride=1, k=3)  # widen
        self.block4 = nn.Sequential(
            layer(base_ch * 2, base_ch * 2, stride=1, k=3),
            ResidualBlock(base_ch * 2, norm),
        )
        self.block5 = nn.Sequential(
            ResidualBlock(base_ch * 2, norm),
            ResidualBlock(base_ch * 2, norm),
        )

    def forward(self, x: torch.Tensor):
        s1 = self.block1(x)
        s2 = self.block2(s1)
        c = self.block3(s2)
        f = self.block5(self.block4(c))
        return f, s2, s1


class CostVolume(nn.Module):
    """Local correlation between two feature maps.

    L2-normalises both inputs so each correlation is a cosine similarity, then
    takes dot products over a ``(2*max_disp+1)^2`` displacement window.

    With ``levels > 1`` the volume is built at multiple scales, widening the
    effective search range at constant per-level cost (experiment E5).
    ``levels=1`` reproduces the baseline.

    ``mode="legacy"`` is how every run up to C3 was trained. Both maps shrink at
    each extra level: f2 by average pooling, f1 by bilinear sampling, and the
    result is enlarged back. From the third level the two filters differ,
    because bilinear sampling without antialiasing reads only the middle 2x2 of
    each 4x4 block, and the pooled f2 is not re-normalised, so those levels are
    not cosine similarities.

    ``mode="full_f1"`` fixes all three. Level ``l`` (``s = 2**l``) average-pools
    f2 by ``s`` and re-normalises it, then compares every full-detail f1 pixel
    ``x`` with it at ``(x + 0.5) / s - 0.5 + d`` (level-``l`` pixels), as RAFT's
    pyramid lookup does. Bilinear upsampling of the pooled map back to f1's grid
    turns that into a correlation with dilation ``s``, computed exactly as
    ``s * s`` ordinary correlations, one per polyphase component. Lookups
    outside the frame are zero, as at level 0.

    Output: ``[B, levels * (2*max_disp+1)^2, H, W]``, channels ordered by level,
    then ``dy``, then ``dx``.
    """

    def __init__(self, max_disp: int = 4, levels: int = 1, mode: str = "legacy"):
        super().__init__()
        if levels < 1:
            raise ValueError("levels must be >= 1")
        if mode not in CORR_MODES:
            raise ValueError(f"unknown corr_mode {mode!r}; expected one of {CORR_MODES}")
        self.max_disp = max_disp
        self.levels = levels
        self.mode = mode

    @property
    def out_channels(self) -> int:
        return self.levels * (2 * self.max_disp + 1) ** 2

    def _single(self, f1: torch.Tensor, f2: torch.Tensor) -> torch.Tensor:
        """Correlate every f1 pixel with its ``(2r+1)^2`` neighbourhood in f2.

        Numerically the same as looping over the offsets and summing
        ``f1 * shifted_f2`` (pinned by a test), but that loop streams the full
        feature maps through memory once per offset and is bandwidth-bound.
        Here f1 is cut into ``t x t`` tiles and each tile is matrix-multiplied
        with the one f2 window covering all of its neighbourhoods, so the
        feature maps are read once. Unneeded products are then discarded.
        """
        b, c, h, w = f1.shape
        r = self.max_disp
        t = max(4, 2 * r)          # tile side
        k = t + 2 * r              # f2 window side
        d = 2 * r + 1
        nh, nw = -(-h // t), -(-w // t)
        pad_h, pad_w = nh * t - h, nw * t - w

        # Autocast would run bmm in fp16; the loop's sum() always ran in fp32.
        with torch.autocast(device_type=f1.device.type, enabled=False):
            tiles = F.pad(f1.float(), [0, pad_w, 0, pad_h])
            tiles = tiles.reshape(b, c, nh, t, nw, t).permute(0, 2, 4, 3, 5, 1)
            tiles = tiles.reshape(-1, t * t, c)
            windows = F.pad(f2.float(), [r, r + pad_w, r, r + pad_h])
            windows = windows.unfold(2, k, t).unfold(3, k, t)
            windows = windows.permute(0, 2, 3, 1, 4, 5).reshape(-1, c, k * k)
            products = torch.bmm(tiles, windows)

        pos = torch.arange(t, device=f1.device)
        off = torch.arange(d, device=f1.device)
        rows = pos[:, None, None, None] + off[None, None, :, None]   # y + dy + r
        cols = pos[None, :, None, None] + off[None, None, None, :]   # x + dx + r
        index = (rows * k + cols).reshape(1, t * t, d * d)
        corr = products.gather(2, index.expand(products.shape[0], -1, -1))
        corr = corr.reshape(b, nh, nw, t, t, d * d).permute(0, 5, 1, 3, 2, 4)
        return corr.reshape(b, d * d, nh * t, nw * t)[:, :, :h, :w]

    def _dilated(self, f1: torch.Tensor, f2: torch.Tensor, s: int) -> torch.Tensor:
        """``corr(x, d) = <f1(x), f2(x + s*d)>``; H and W must divide by ``s``.

        Pixels ``x`` and ``x + s*d`` share a polyphase component, so each of the
        ``s * s`` components is an ordinary correlation on an ``H/s x W/s`` grid.
        """
        if s == 1:
            return self._single(f1, f2)
        b, c, h, w = f1.shape

        def split(x):  # [B, C, H, W] -> [B*s*s, C, H/s, W/s], phase-major
            x = x.reshape(b, c, h // s, s, w // s, s).permute(0, 3, 5, 1, 2, 4)
            return x.reshape(b * s * s, c, h // s, w // s)

        corr = self._single(split(f1), split(f2))
        d = corr.shape[1]
        corr = corr.reshape(b, s, s, d, h // s, w // s).permute(0, 3, 4, 1, 5, 2)
        return corr.reshape(b, d, h, w)

    def _full_f1(self, f1: torch.Tensor, f2: torch.Tensor) -> list[torch.Tensor]:
        """Every level at f1's resolution; ``f1`` and ``f2`` already unit length."""
        h, w = f1.shape[-2:]
        step = 2 ** (self.levels - 1)
        pad = [0, -w % step, 0, -h % step]
        f2p = F.pad(f2, pad, mode="replicate") if any(pad) else f2
        size = f2p.shape[-2:]
        # Zeros outside the frame, as _single gives at level 0.
        f1p = F.pad(f1, pad) if any(pad) else f1
        out = [self._single(f1, f2)]
        for lvl in range(1, self.levels):
            s = 2**lvl
            pooled = F.normalize(F.avg_pool2d(f2p, s, stride=s), p=2, dim=1)
            up = F.interpolate(pooled, size=size, mode="bilinear", align_corners=False)
            up = F.normalize(up, p=2, dim=1)
            if any(pad):  # lookups past the real frame read zeros
                up = F.pad(up[:, :, :h, :w], pad)
            out.append(self._dilated(f1p, up, s)[:, :, :h, :w])
        return out

    def forward(self, f1: torch.Tensor, f2: torch.Tensor) -> torch.Tensor:
        f1 = F.normalize(f1, p=2, dim=1)
        f2 = F.normalize(f2, p=2, dim=1)
        if self.mode == "full_f1":
            return torch.cat(self._full_f1(f1, f2), dim=1)
        out = [self._single(f1, f2)]
        h, w = f1.shape[-2:]
        # avg_pool2d drops an odd last row or column but interpolate keeps it, so
        # the two frames would drift apart. Pad until every level halves exactly.
        step = 2 ** (self.levels - 1)
        pad = [0, -w % step, 0, -h % step]
        if any(pad):
            f1, f2 = (F.pad(f, pad, mode="replicate") for f in (f1, f2))
        size = f1.shape[-2:]
        f2_lvl = f2
        for _ in range(self.levels - 1):
            f2_lvl = F.avg_pool2d(f2_lvl, 2, stride=2)
            f1_lvl = F.interpolate(
                f1, size=f2_lvl.shape[-2:], mode="bilinear", align_corners=False
            )
            corr = self._single(F.normalize(f1_lvl, p=2, dim=1), f2_lvl)
            corr = F.interpolate(corr, size=size, mode="bilinear", align_corners=False)
            out.append(corr[:, :, :h, :w])
        return torch.cat(out, dim=1)


class CostVolumeEncoder(nn.Module):
    """Compress the wide cost-volume channel axis before the GRU."""

    def __init__(self, in_ch: int, out_ch: int = 64, norm: str = "batch"):
        super().__init__()
        mid = max(in_ch // 2, out_ch)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, mid, 3, padding=1, bias=_bias(norm)), _norm_layer(norm, mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, out_ch, 3, padding=1, bias=_bias(norm)),
            _norm_layer(norm, out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConvGRUCell(nn.Module):
    """Convolutional GRU. One instance is reused across iterations (tied weights)."""

    def __init__(self, input_ch: int, hidden_ch: int, kernel: int = 3):
        super().__init__()
        pad = kernel // 2
        combined = input_ch + hidden_ch
        self.update = nn.Conv2d(combined, hidden_ch, kernel, padding=pad)
        self.reset = nn.Conv2d(combined, hidden_ch, kernel, padding=pad)
        self.cand = nn.Conv2d(combined, hidden_ch, kernel, padding=pad)
        self.hidden_ch = hidden_ch

    def forward(self, x: torch.Tensor, h: torch.Tensor | None = None) -> torch.Tensor:
        if h is None:
            h = x.new_zeros(x.size(0), self.hidden_ch, x.size(2), x.size(3))
        xh = torch.cat([x, h], dim=1)
        z = torch.sigmoid(self.update(xh))
        r = torch.sigmoid(self.reset(xh))
        q = torch.tanh(self.cand(torch.cat([x, r * h], dim=1)))
        return (1 - z) * h + z * q


class FlowDecoder(nn.Module):
    """Learned multi-scale upsampler with skip fusion from img1's encoder.

    Returns ``(flow_s2, flow_s1, flow_full)`` at ``(H/4, H/2, H)``.
    """

    def __init__(
        self,
        gru_ch: int = 64,
        skip2_ch: int = 64,
        skip1_ch: int = 64,
        widths: tuple[int, int, int] = (64, 32, 16),
        norm: str = "batch",
    ):
        super().__init__()
        w1, w2, w3 = widths

        def block(inc, outc):
            return nn.Sequential(
                nn.Conv2d(inc, outc, 3, padding=1, bias=_bias(norm)),
                _norm_layer(norm, outc),
                nn.ReLU(inplace=True),
            )

        self.up1 = block(gru_ch, w1)
        self.fuse1 = block(w1 + skip2_ch, w1)
        self.head_s2 = nn.Conv2d(w1, 2, 3, padding=1)

        self.up2 = block(w1, w2)
        self.fuse2 = block(w2 + skip1_ch, w2)
        self.head_s1 = nn.Conv2d(w2, 2, 3, padding=1)

        self.up3 = block(w2, w3)
        self.head_full = nn.Conv2d(w3, 2, 3, padding=1)

    def forward(self, h, skip2, skip1):
        x = self.fuse1(torch.cat([self.up1(h), skip2], dim=1))
        flow_s2 = self.head_s2(x)

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        x = self.fuse2(torch.cat([self.up2(x), skip1], dim=1))
        flow_s1 = self.head_s1(x)

        x = F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)
        flow_full = self.head_full(self.up3(x))
        return flow_s2, flow_s1, flow_full


class GlobalInit(nn.Module):
    """A starting flow from matching every coarse pixel with every other one.

    Two blocks take the 1/4-scale features to 1/16 (``stride=4``: both stride 2)
    or 1/8 (``stride=2``: the second keeps the size). Each frame-1 pixel's cosine
    similarities with all of frame 2 go through a softmax with a learned
    temperature, and the expected position (soft-argmax) gives its displacement.
    The transposed similarities give the backward flow at no extra cost.

    ``window`` > 0 takes the expectation only within ``2*window+1`` cells of the
    best match, so a second, distant match is not averaged in. ``confidence``
    also returns how sure each match is (see ``confidence``).
    """

    def __init__(self, in_ch: int, ch: int = 128, norm: str = "batch",
                 temperature: float = 0.1, stride: int = 4, window: int = 0):
        super().__init__()
        if stride not in (2, 4):
            raise ValueError(f"stride must be 2 or 4, got {stride}")
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, ch, 3, stride=2, padding=1, bias=_bias(norm)),
            _norm_layer(norm, ch), nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, stride=stride // 2, padding=1, bias=_bias(norm)),
            _norm_layer(norm, ch), nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 1),
        )
        self.log_temperature = nn.Parameter(torch.tensor(math.log(temperature)))
        self.stride, self.window = stride, window
        if stride == 2:
            # The same weights fit both strides, so a 1/8 checkpoint would load into
            # a 1/16 model without an error. This buffer makes strict loading refuse.
            self.register_buffer("fine_marker", torch.ones(()))

    @staticmethod
    def match(g1: torch.Tensor, g2: torch.Tensor, temperature, backward: bool = False,
              window: int = 0, confidence: bool = False):
        """Soft-argmax flows from unit features ``[B, C, h, w]``.

        Returns ``(fw, bw | None, conf_fw | None, conf_bw | None)``; flows are in
        units of the feature grid, confidences ``[B, CONF_CHANNELS, h, w]``.
        """
        b, _, h, w = g1.shape
        with torch.autocast(device_type=g1.device.type, enabled=False):
            a, c = g1.float().flatten(2), g2.float().flatten(2)
            logits = torch.bmm(a.transpose(1, 2), c) / temperature   # [B, hw1, hw2]
            ys, xs = torch.meshgrid(torch.arange(h, device=g1.device, dtype=torch.float32),
                                    torch.arange(w, device=g1.device, dtype=torch.float32),
                                    indexing="ij")
            coords = torch.stack([xs, ys], -1).reshape(1, h * w, 2)

            def near_best(lg, k):
                """``[B, hw1, hw2]`` True within ``k`` cells of each row's best match."""
                best = coords[0][lg.argmax(-1)]                       # [B, hw1, 2]
                return ((coords[0, None, None, :, 0] - best[..., 0:1]).abs() <= k) & \
                       ((coords[0, None, None, :, 1] - best[..., 1:2]).abs() <= k)

            def one_way(lg):
                prob = lg.softmax(-1)
                if window > 0:
                    windowed = lg.masked_fill(~near_best(lg, window), float("-inf"))
                    flow_prob = windowed.softmax(-1)
                else:
                    flow_prob = prob
                flow = (flow_prob @ coords - coords).transpose(1, 2).reshape(b, 2, h, w)
                conf = None
                if confidence:
                    with torch.no_grad():
                        peak = prob.amax(-1)
                        mass = (prob * near_best(lg, 2)).sum(-1)
                        entropy = -(prob * prob.clamp_min(1e-12).log()).sum(-1)
                        sharp = 1 - entropy / math.log(h * w) if h * w > 1 else torch.ones_like(peak)
                        conf = torch.stack([peak, mass, sharp], 1).reshape(b, CONF_CHANNELS, h, w)
                return flow, conf

            fw, conf_fw = one_way(logits)
            bw = conf_bw = None
            if backward:
                bw, conf_bw = one_way(logits.transpose(1, 2))
        return fw, bw, conf_fw, conf_bw

    def forward(self, f1: torch.Tensor, f2: torch.Tensor, backward: bool = False,
                confidence: bool = False):
        g1, g2 = F.normalize(self.net(torch.cat([f1, f2])), p=2, dim=1).chunk(2)
        temperature = self.log_temperature.float().exp().clamp(min=0.01)
        return self.match(g1, g2, temperature, backward, self.window, confidence)


def start_fits(f1: torch.Tensor, f2: torch.Tensor, flow: torch.Tensor,
               margin: float, patch: int = 9, reach: int = 2) -> torch.Tensor:
    """Where the starting ``flow`` matches better than zero motion: ``[B, 1, H, W]``.

    A guess's score is the cosine similarity of the two frames' features, averaged
    over ``patch x patch`` pixels around each pixel and then the best within
    ``reach`` cells of where the guess lands, since a coarse start is rarely exact.
    The start must beat zero motion by ``margin``. Uses no weights or gradients.
    """
    with torch.no_grad(), torch.autocast(device_type=f1.device.type, enabled=False):
        f1, f2 = F.normalize(f1.float(), p=2, dim=1), f2.float()
        near = CostVolume(max_disp=reach)

        def fit(moved):
            corr = near._single(f1, F.normalize(moved, p=2, dim=1))
            corr = F.avg_pool2d(corr, patch, stride=1, padding=patch // 2,
                                count_include_pad=False)
            return corr.amax(1, keepdim=True)

        return fit(warp(f2, flow.detach().float())) > fit(f2) + margin


def fb_consistency(flow_fw: torch.Tensor, flow_bw: torch.Tensor) -> torch.Tensor:
    """The forward-backward check, as GRU input channels ``[B, 3, H, W]``.

    Channel 0 is ``log1p(e / bound)``, where ``e = |F_fw + F_bw(x + F_fw)|^2`` and
    ``bound = 0.01 (|F_fw|^2 + |F_bw(x + F_fw)|^2) + 0.5`` (UnFlow's test, here in
    1/4-scale pixels). It is near zero where the two flows agree and grows where
    a pixel is hidden in the other frame. Channel 1 is 1 where ``x + F_fw`` leaves
    the frame. Channel 2 is 1, meaning the check is available.
    """
    bw = warp(flow_bw, flow_fw)
    e = (flow_fw + bw).pow(2).sum(1, keepdim=True)
    bound = 0.01 * (flow_fw.pow(2).sum(1, keepdim=True) + bw.pow(2).sum(1, keepdim=True)) + 0.5
    leaves = 1.0 - in_bounds_mask(flow_fw)
    return torch.cat([torch.log1p(e / bound), leaves, torch.ones_like(leaves)], dim=1)


@dataclass
class FlowOutput:
    """Model output.

    Attributes:
        flows: ``(flow_s2, flow_s1, flow_full)`` at ``(H/4, H/2, H)``, the
            supervised three-scale interface. Unchanged from the baseline.
        coarse_flows: the per-iteration accumulated flow at ``H/4``, one entry
            per GRU iteration. Empty unless ``return_coarse=True``. The baseline
            discards these; the sequence loss (E2) supervises them.
        init_flow: the global match at 1/16 or 1/8 scale (``init_mode``),
            which its own loss supervises, before ``init_margin`` drops any
            of it; otherwise ``None``.
        states: ``(hidden, running flow)`` after each iteration, and
        skips: img1's ``(s2, s1)``, both only with ``return_states=True``, so any
            iteration count can be decoded from one pass.
    """

    flows: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    coarse_flows: list[torch.Tensor]
    init_flow: torch.Tensor | None = None
    states: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    skips: tuple[torch.Tensor, torch.Tensor] | None = None

    def __iter__(self):
        # Backwards compatible with `flow_s2, flow_s1, flow_full = model(...)`.
        return iter(self.flows)

    def __getitem__(self, i):
        return self.flows[i]

    @property
    def final(self) -> torch.Tensor:
        """Full-resolution prediction — the tensor inference uses."""
        return self.flows[-1]


class OpticalFlowNet(nn.Module):
    """RAFT-inspired iterative flow network.

    Args:
        base_ch: encoder width. Must be even.
        max_disp: cost-volume search radius at H/4. Full-resolution reach per
            lookup is ``4 * max_disp`` pixels.
        n_iters: GRU refinement iterations.
        corr_levels: cost-volume pyramid levels (1 = baseline).
        norm: encoder normalisation (``batch`` = baseline), and also the
            loop's and decoder's unless those are given.
        decoder_widths: decoder trunk widths. The baseline hard-coded
            ``(64, 32, 16)`` regardless of ``base_ch``.
        residual_flow: output = enlarged running flow + decoder correction.
            The running flow is detached before every iteration (the GRU state
            is not) and kept in fp32. Adds no parameters, only a
            ``residual_marker`` buffer so checkpoints cannot load into the
            other design. ``False`` reproduces the baseline exactly.
        corr_mode: ``legacy`` or ``full_f1`` (see ``CostVolume``). ``full_f1``
            adds a ``pyramid_marker`` buffer for the same reason.
        loop_norm, decoder_norm: normalisation of the in-loop cost-volume
            encoder and of the decoder; ``None`` means ``norm``.
        joint_encoder: encode both frames in one call. Changes training only.
        init_mode: ``zero``, ``global16`` or ``global8`` (see ``GlobalInit``).
        init_window: with a global start, take the soft-argmax only within this
            many cells of the best match; 0 uses the whole frame.
        init_confidence: give the GRU, at every step, how sure the global match
            was (``GlobalInit.match``), so it can learn where to distrust it.
        init_margin: with a global start, use it only at pixels where it matches
            better than zero motion by this much (``start_fits``) and start the
            others from zero; ``None`` always uses it. Adds no weights.
        fb_occlusion: also estimate the backward flow, in lockstep, and give the
            GRU the forward-backward check. The backward pass never carries
            gradients.
        fb_dropout: in training, the share of samples whose check is replaced by
            "not available", so the model also works without the backward pass.
    """

    def __init__(
        self,
        base_ch: int = 64,
        max_disp: int = 8,
        n_iters: int = 6,
        corr_levels: int = 1,
        norm: str = "batch",
        decoder_widths: tuple[int, int, int] = (64, 32, 16),
        residual_flow: bool = False,
        corr_mode: str = "legacy",
        loop_norm: str | None = None,
        decoder_norm: str | None = None,
        joint_encoder: bool = False,
        init_mode: str = "zero",
        init_window: int = 0,
        init_confidence: bool = False,
        init_margin: float | None = None,
        fb_occlusion: bool = False,
        fb_dropout: float = 0.0,
    ):
        super().__init__()
        if base_ch % 2 != 0:
            raise ValueError(f"base_ch must be even, got {base_ch}")
        if init_mode not in INIT_MODES:
            raise ValueError(f"unknown init_mode {init_mode!r}; expected one of {INIT_MODES}")
        if init_mode == "zero" and (init_window or init_confidence or init_margin is not None):
            raise ValueError("init_window, init_confidence and init_margin need a global "
                             "init_mode")
        loop_norm = loop_norm or norm
        decoder_norm = decoder_norm or norm

        self.encoder = Encoder(3, base_ch, norm)
        self.cost_vol = CostVolume(max_disp=max_disp, levels=corr_levels, mode=corr_mode)
        self.cv_enc = CostVolumeEncoder(self.cost_vol.out_channels, base_ch, loop_norm)

        self.flow_enc = nn.Sequential(
            nn.Conv2d(2, base_ch // 2, 7, padding=3, bias=False), nn.ReLU(inplace=True),
            nn.Conv2d(base_ch // 2, base_ch // 2, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
        )
        # f1 (2*base_ch) + cost volume (base_ch) + flow (base_ch//2) [+ check]
        gru_in = base_ch * 2 + base_ch + base_ch // 2
        if fb_occlusion:
            self.occ_enc = nn.Sequential(
                nn.Conv2d(FB_CHANNELS, base_ch // 4, 3, padding=1), nn.ReLU(inplace=True))
            gru_in += base_ch // 4
        if init_confidence:
            self.conf_enc = nn.Sequential(
                nn.Conv2d(CONF_CHANNELS, base_ch // 4, 3, padding=1), nn.ReLU(inplace=True))
            gru_in += base_ch // 4
        self.gru = ConvGRUCell(input_ch=gru_in, hidden_ch=base_ch)
        self.decoder = FlowDecoder(
            base_ch, base_ch, base_ch, decoder_widths, decoder_norm
        )
        self.flow_head_coarse = nn.Conv2d(base_ch, 2, 1)
        if init_mode != "zero":
            self.global_init = GlobalInit(base_ch * 2, 128, norm,
                                          stride=4 if init_mode == "global16" else 2,
                                          window=init_window)
        self.n_iters = n_iters
        self.residual_flow = residual_flow
        self.joint_encoder = joint_encoder
        self.init_mode = init_mode
        self.init_confidence = init_confidence
        self.init_margin = init_margin
        self.fb_occlusion = fb_occlusion
        self.fb_dropout = fb_dropout
        if residual_flow:
            # Both designs have the same weights, so without this a checkpoint would
            # load into the wrong one without an error and give wrong flow.
            self.register_buffer("residual_marker", torch.ones(()))
        if corr_mode == "full_f1":
            self.register_buffer("pyramid_marker", torch.ones(()))  # same reason

    def decode(self, h, flow, skip2, skip1):
        """Decode GRU state ``h`` and its running ``flow`` (H/4) into three scales."""
        flows = self.decoder(h, skip2, skip1)
        if not self.residual_flow:
            return flows
        # fp16 can only represent large flow coarsely, and this is the output.
        with torch.autocast(device_type=h.device.type, enabled=False):
            return tuple(resize_flow(flow.float(), *r.shape[-2:]) + r.float()
                         for r in flows)

    def _encode(self, img1, img2):
        """``(f1, f2, s2, s1)``: features of both frames and img1's skips."""
        if self.joint_encoder:
            f, s2, s1 = self.encoder(torch.cat([img1, img2]))
            b = img1.shape[0]
            return f[:b], f[b:], s2[:b], s1[:b]
        f1, s2, s1 = self.encoder(img1)
        f2, _, _ = self.encoder(img2)
        return f1, f2, s2, s1

    def _step(self, ref, other, flow, h, check, conf=None):
        """One refinement step from ``ref``'s point of view."""
        if self.residual_flow:
            flow = flow.detach()  # each step learns its own update
        # flow is ref->other, so warping other brings it into ref's frame.
        cv_f = self.cv_enc(self.cost_vol(ref, warp(other, flow)))
        inputs = [ref, cv_f, self.flow_enc(flow)]
        if check is not None:
            inputs.append(self.occ_enc(check.to(cv_f.dtype)))
        if conf is not None:
            inputs.append(self.conf_enc(conf.to(cv_f.dtype)))
        h = self.gru(torch.cat(inputs, dim=1), h)
        return flow + self.flow_head_coarse(h), h

    def _drop_check(self, check: torch.Tensor) -> torch.Tensor:
        """In training, mark ``fb_dropout`` of the samples' checks as unavailable."""
        if not (self.training and self.fb_dropout > 0):
            return check
        keep = (torch.rand(check.shape[0], 1, 1, 1, device=check.device)
                >= self.fb_dropout).to(check.dtype)
        return check * keep

    def forward(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
        n_iters: int | None = None,
        return_coarse: bool = False,
        return_states: bool = False,
        fb_check: bool = True,
    ) -> FlowOutput:
        """Estimate flow from ``img1`` to ``img2``.

        Args:
            img1, img2: ``[B, 3, H, W]``, ImageNet-normalised.
            n_iters: override the refinement count (used by the E3 sweep).
            return_coarse: also return the per-iteration coarse flows.
            return_states: also return each iteration's state and img1's skips.
            fb_check: with ``fb_occlusion``, ``False`` skips the backward pass and
                tells the GRU the check is unavailable (1x cost).
        """
        iters = self.n_iters if n_iters is None else n_iters
        f1, f2, s2, s1 = self._encode(img1, img2)

        b, _, hc, wc = f1.shape
        dtype = torch.float32 if self.residual_flow else f1.dtype
        both = self.fb_occlusion and fb_check
        init = init_bw = conf = conf_bw = None
        if self.init_mode != "zero":
            init, init_bw, conf, conf_bw = self.global_init(
                f1, f2, backward=both, confidence=self.init_confidence)
            flow_coarse = resize_flow(init, hc, wc).to(dtype)
            flow_bw = resize_flow(init_bw, hc, wc).to(dtype) if both else None
            if self.init_margin is not None:
                flow_coarse = flow_coarse * start_fits(f1, f2, flow_coarse, self.init_margin)
                if both:
                    flow_bw = flow_bw * start_fits(f2, f1, flow_bw, self.init_margin)
            if conf is not None:
                conf = F.interpolate(conf, (hc, wc), mode="bilinear", align_corners=False)
                if conf_bw is not None:
                    conf_bw = F.interpolate(conf_bw, (hc, wc), mode="bilinear",
                                            align_corners=False)
        else:
            flow_coarse = f1.new_zeros(b, 2, hc, wc, dtype=dtype)
            flow_bw = f1.new_zeros(b, 2, hc, wc, dtype=dtype) if both else None
        h = h_bw = None
        coarse: list[torch.Tensor] = []
        states: list[tuple[torch.Tensor, torch.Tensor]] = []

        for _ in range(iters):
            check = check_bw = None
            if self.fb_occlusion:
                if both:
                    fw_d, bw_d = flow_coarse.detach().float(), flow_bw.detach().float()
                    check = self._drop_check(fb_consistency(fw_d, bw_d))
                    check_bw = self._drop_check(fb_consistency(bw_d, fw_d))
                else:
                    check = f1.new_zeros(b, FB_CHANNELS, hc, wc)
            if both:
                # The backward pass only feeds the check, so it needs no gradients.
                with torch.no_grad():
                    flow_bw, h_bw = self._step(f2, f1, flow_bw, h_bw, check_bw, conf_bw)
            flow_coarse, h = self._step(f1, f2, flow_coarse, h, check, conf)
            if return_coarse:
                coarse.append(flow_coarse)
            if return_states:
                states.append((h, flow_coarse))

        return FlowOutput(self.decode(h, flow_coarse, s2, s1), coarse, init,
                          states if return_states else None,
                          (s2, s1) if return_states else None)
