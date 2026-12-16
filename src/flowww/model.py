"""Model definition.

Ported verbatim in behaviour from the original notebook (commit ``5c6674b``).
The topology is deliberately unchanged from the trained baseline:

    shared encoder -> cost volume -> cost-volume encoder
                   -> ConvGRU iterative refinement
                   -> multi-scale decoder with img1 skips

Only two things differ from the notebook, both opt-in and both default-off so
the baseline is reproducible:

* ``norm`` selects the encoder normalisation layer (experiment E6).
* ``forward`` can additionally return the per-iteration coarse flows, which the
  sequence loss needs (experiment E2). The returned three-scale tuple is
  unchanged, so existing consumers are unaffected.
* ``residual_flow`` makes each output the enlarged running flow plus a decoder
  correction, detaches the running flow at the start of every iteration and
  keeps it in fp32. Off, the model is unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ops import resize_flow, warp


def _norm_layer(kind: str, ch: int) -> nn.Module:
    """Build a normalisation layer by name.

    ``batch`` reproduces the trained baseline. ``instance`` matches RAFT's
    feature encoder: because the encoder is applied separately to each frame,
    BatchNorm normalises the two frames with different batch statistics before
    they are correlated, which InstanceNorm avoids.
    """
    if kind == "batch":
        return nn.BatchNorm2d(ch)
    if kind == "instance":
        return nn.InstanceNorm2d(ch, affine=True)
    if kind == "group":
        return nn.GroupNorm(min(8, ch), ch)
    raise ValueError(f"unknown norm {kind!r}; expected batch|instance|group")


class ResidualBlock(nn.Module):
    """3x3 Conv-Norm-ReLU-Conv-Norm with an identity skip, then ReLU."""

    def __init__(self, ch: int, norm: str = "batch"):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1, bias=False), _norm_layer(norm, ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch, ch, 3, padding=1, bias=False), _norm_layer(norm, ch),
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
                nn.Conv2d(inc, outc, k, stride=stride, padding=k // 2, bias=False),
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

    Both maps shrink at each extra level: f2 by average pooling, f1 by bilinear
    sampling. RAFT differs, keeping f1 at full resolution and pooling only f2's side.
    From the third level the two filters also differ, because bilinear sampling
    without antialiasing reads only the middle 2x2 of each 4x4 block. Changing
    either would need a retrain, since the reported results use this design.

    Output: ``[B, levels * (2*max_disp+1)^2, H, W]``.
    """

    def __init__(self, max_disp: int = 4, levels: int = 1):
        super().__init__()
        if levels < 1:
            raise ValueError("levels must be >= 1")
        self.max_disp = max_disp
        self.levels = levels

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

    def forward(self, f1: torch.Tensor, f2: torch.Tensor) -> torch.Tensor:
        f1 = F.normalize(f1, p=2, dim=1)
        f2 = F.normalize(f2, p=2, dim=1)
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
            nn.Conv2d(in_ch, mid, 3, padding=1, bias=False), _norm_layer(norm, mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, out_ch, 3, padding=1, bias=False), _norm_layer(norm, out_ch),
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
                nn.Conv2d(inc, outc, 3, padding=1, bias=False),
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


@dataclass
class FlowOutput:
    """Model output.

    Attributes:
        flows: ``(flow_s2, flow_s1, flow_full)`` at ``(H/4, H/2, H)``, the
            supervised three-scale interface. Unchanged from the baseline.
        coarse_flows: the per-iteration accumulated flow at ``H/4``, one entry
            per GRU iteration. Empty unless ``return_coarse=True``. The baseline
            discards these; the sequence loss (E2) supervises them.
    """

    flows: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    coarse_flows: list[torch.Tensor]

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
        norm: encoder/decoder normalisation (``batch`` = baseline).
        decoder_widths: decoder trunk widths. The baseline hard-coded
            ``(64, 32, 16)`` regardless of ``base_ch``.
        residual_flow: output = enlarged running flow + decoder correction.
            The running flow is detached before every iteration (the GRU state
            is not) and kept in fp32. Adds no parameters, only a
            ``residual_marker`` buffer so checkpoints cannot load into the
            other design. ``False`` reproduces the baseline exactly.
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
    ):
        super().__init__()
        if base_ch % 2 != 0:
            raise ValueError(f"base_ch must be even, got {base_ch}")

        self.encoder = Encoder(3, base_ch, norm)
        self.cost_vol = CostVolume(max_disp=max_disp, levels=corr_levels)
        self.cv_enc = CostVolumeEncoder(self.cost_vol.out_channels, base_ch, norm)

        self.flow_enc = nn.Sequential(
            nn.Conv2d(2, base_ch // 2, 7, padding=3, bias=False), nn.ReLU(inplace=True),
            nn.Conv2d(base_ch // 2, base_ch // 2, 3, padding=1, bias=False),
            nn.ReLU(inplace=True),
        )
        # f1 (2*base_ch) + cost volume (base_ch) + flow (base_ch//2)
        self.gru = ConvGRUCell(
            input_ch=base_ch * 2 + base_ch + base_ch // 2, hidden_ch=base_ch
        )
        self.decoder = FlowDecoder(
            base_ch, base_ch, base_ch, decoder_widths, norm
        )
        self.flow_head_coarse = nn.Conv2d(base_ch, 2, 1)
        self.n_iters = n_iters
        self.residual_flow = residual_flow
        if residual_flow:
            # Both designs have the same weights, so without this a checkpoint would
            # load into the wrong one without an error and give wrong flow.
            self.register_buffer("residual_marker", torch.ones(()))

    def decode(self, h, flow, skip2, skip1):
        """Decode GRU state ``h`` and its running ``flow`` (H/4) into three scales."""
        flows = self.decoder(h, skip2, skip1)
        if not self.residual_flow:
            return flows
        # fp16 can only represent large flow coarsely, and this is the output.
        with torch.autocast(device_type=h.device.type, enabled=False):
            return tuple(resize_flow(flow.float(), *r.shape[-2:]) + r.float()
                         for r in flows)

    def forward(
        self,
        img1: torch.Tensor,
        img2: torch.Tensor,
        n_iters: int | None = None,
        return_coarse: bool = False,
    ) -> FlowOutput:
        """Estimate flow from ``img1`` to ``img2``.

        Args:
            img1, img2: ``[B, 3, H, W]``, ImageNet-normalised.
            n_iters: override the refinement count (used by the E3 sweep).
            return_coarse: also return the per-iteration coarse flows.
        """
        iters = self.n_iters if n_iters is None else n_iters

        f1, s2, s1 = self.encoder(img1)
        f2, _, _ = self.encoder(img2)

        b, _, hc, wc = f1.shape
        dtype = torch.float32 if self.residual_flow else f1.dtype
        flow_coarse = f1.new_zeros(b, 2, hc, wc, dtype=dtype)
        h = None
        coarse: list[torch.Tensor] = []

        for _ in range(iters):
            if self.residual_flow:
                flow_coarse = flow_coarse.detach()  # each step learns its own update
            # flow is img1->img2, so warping f2 brings it into img1's frame.
            f2_warped = warp(f2, flow_coarse)
            cv_f = self.cv_enc(self.cost_vol(f1, f2_warped))
            flow_f = self.flow_enc(flow_coarse)
            h = self.gru(torch.cat([f1, cv_f, flow_f], dim=1), h)
            flow_coarse = flow_coarse + self.flow_head_coarse(h)
            if return_coarse:
                coarse.append(flow_coarse)

        return FlowOutput(self.decode(h, flow_coarse, s2, s1), coarse)
