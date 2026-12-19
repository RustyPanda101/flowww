"""Synthetic layered frame pairs with exact flow and occlusion (v0.9, local checks).

Each pair is a textured background and a few textured objects, each layer moved
by its own affine motion and drawn back to front. Because every pixel's layer is
known in both frames, the flow and the occlusion mask are exact: a frame-1
pixel is occluded when its destination leaves the frame or is covered by
another layer in frame 2.

It is cheap, needs no download, and lets each v0.9 change be checked in minutes
on a laptop GPU before a server run:

* large motion: objects move up to ``max_motion`` px, the background half that.
  ``motion="disc"`` spreads each layer's shift evenly over that disc;
  ``motion="mix"`` makes a layer fast (at least ``FAST`` px) with probability
  ``fast_prob`` and slow otherwise, so the share of fast motion is set directly
  while the range stays the same;
* occlusion: objects cover and uncover each other and the background;
* small detail: ``thin_prob`` of the objects are bars 2-5 px wide.

``ToyFlowDataset`` returns ``(img1, img2, flow)`` like ``FlyingChairsDataset``,
so ``train.run`` can train on it, and ``(img1, img2, flow, occluded, index)``
like ``SintelDataset`` with ``with_occlusion=True``, so ``sintel.Tally`` can
score it by motion and occlusion. ``score`` does that for a checkpoint.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .data import to_tensors

VAL_SEED = 1_000_003  # validation pairs never overlap training pairs
FAST = 40.0           # px: the boundary of Sintel's fastest group (s40+)
MOTIONS = ("disc", "mix")


def _texture(rng: np.random.Generator, h: int, w: int) -> np.ndarray:
    """A multi-scale noise texture with a random tint, ``[h, w, 3]`` in 0..255."""
    img = np.zeros((h, w, 3), np.float32)
    for cell, weight in ((48, 1.0), (16, 0.7), (5, 0.5), (2, 0.25)):
        small = rng.random((h // cell + 2, w // cell + 2, 3)).astype(np.float32)
        img += weight * cv2.resize(small, (w, h), interpolation=cv2.INTER_CUBIC)
    img -= img.min()
    img /= max(float(img.max()), 1e-6)
    tint = rng.uniform(0.4, 1.0, 3).astype(np.float32)
    return np.clip(img * tint * 255 + rng.uniform(-30, 30), 0, 255)


def _speed(rng, cap: float, fast_prob: float) -> float:
    """A layer's speed for ``motion="mix"``: fast (``FAST``..cap) or slow (0..FAST)."""
    if cap > FAST and rng.random() < fast_prob:
        return float(rng.uniform(FAST, cap))
    return float(rng.uniform(0, min(FAST, cap)))


def _affine(rng, centre, max_shift, max_rot=10.0, max_zoom=0.08, speed=None):
    """``(M, t)`` with ``A(p) = M p + t``: rotate and zoom about ``centre``, then shift.

    The shift is uniform over the disc of radius ``max_shift``, or has length
    ``speed`` in a random direction when ``speed`` is given.
    """
    angle = math.radians(rng.uniform(-max_rot, max_rot))
    zoom = 1 + rng.uniform(-max_zoom, max_zoom)
    m = zoom * np.array([[math.cos(angle), -math.sin(angle)],
                         [math.sin(angle), math.cos(angle)]], np.float64)
    radius = max_shift * math.sqrt(rng.random()) if speed is None else speed
    theta = rng.uniform(0, 2 * math.pi)
    shift = radius * np.array([math.cos(theta), math.sin(theta)])
    c = np.asarray(centre, np.float64)
    return m, c - m @ c + shift


def _shape_mask(rng, h, w, thin: bool, scale: float = 1.0) -> tuple[np.ndarray, tuple[float, float]]:
    """A filled polygon (or a thin bar) in frame-1 coordinates, and its centre."""
    mask = np.zeros((h, w), np.uint8)
    cx, cy = rng.uniform(0.1 * w, 0.9 * w), rng.uniform(0.1 * h, 0.9 * h)
    if thin:
        length = rng.uniform(0.25, 0.7) * min(h, w)
        width = rng.uniform(2, 5)
        a = rng.uniform(0, math.pi)
        dx, dy = math.cos(a) * length / 2, math.sin(a) * length / 2
        nx, ny = -math.sin(a) * width / 2, math.cos(a) * width / 2
        pts = [(cx - dx + nx, cy - dy + ny), (cx + dx + nx, cy + dy + ny),
               (cx + dx - nx, cy + dy - ny), (cx - dx - nx, cy - dy - ny)]
    else:
        n = int(rng.integers(5, 10))
        base = rng.uniform(0.05, 0.22) * min(h, w) * scale
        angles = np.sort(rng.uniform(0, 2 * math.pi, n))
        radii = base * rng.uniform(0.6, 1.4, n)
        pts = [(cx + r * math.cos(a), cy + r * math.sin(a)) for a, r in zip(angles, radii)]
    # Sub-pixel accurate edges: draw at 16x precision.
    poly = np.round(np.array(pts) * 16).astype(np.int32)
    cv2.fillPoly(mask, [poly], 1, lineType=cv2.LINE_8, shift=4)
    return mask, (cx, cy)


def render_pair(rng: np.random.Generator, size=(192, 256), objects=(2, 6),
                max_motion: float = 96.0, thin_prob: float = 0.3, motion: str = "disc",
                fast_prob: float = 0.5, object_scale: float = 1.0):
    """One pair: ``(img1, img2, flow, occluded)``.

    Images are ``[H, W, 3]`` uint8 RGB, flow ``[H, W, 2]`` float32 in pixels
    (frame 1 to frame 2), ``occluded`` ``[H, W]`` bool.
    """
    if motion not in MOTIONS:
        raise ValueError(f"unknown motion {motion!r}; expected one of {MOTIONS}")
    h, w = size
    pad = int(math.ceil(max_motion * 1.5)) + 8     # texture beyond the frame edges
    ch, cw = h + 2 * pad, w + 2 * pad
    ys, xs = np.mgrid[0:h, 0:w].astype(np.float64)

    layers = [(np.ones((h, w), np.uint8), (w / 2, h / 2), max_motion / 2)]
    for _ in range(int(rng.integers(objects[0], objects[1] + 1))):
        mask, centre = _shape_mask(rng, h, w, rng.random() < thin_prob, object_scale)
        layers.append((mask, centre, max_motion))

    img1 = np.zeros((h, w, 3), np.float32)
    img2 = np.zeros((h, w, 3), np.float32)
    label1 = np.zeros((h, w), np.int32)
    label2 = np.full((h, w), -1, np.int32)
    flow = np.zeros((h, w, 2), np.float32)
    for k, (mask, centre, shift) in enumerate(layers):
        speed = _speed(rng, shift, fast_prob) if motion == "mix" else None
        m, t = _affine(rng, centre, shift, max_rot=3.0 if k == 0 else 10.0,
                       max_zoom=0.03 if k == 0 else 0.08, speed=speed)
        texture = _texture(rng, ch, cw)
        canvas_mask = np.ones((ch, cw), np.uint8) if k == 0 else np.pad(mask, pad)
        # Canvas coordinates are frame-1 coordinates + pad.
        to2 = np.hstack([m, (t - m @ np.array([pad, pad]))[:, None]])
        warped = cv2.warpAffine(texture, to2, (w, h), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REFLECT)
        mask2 = cv2.warpAffine(canvas_mask, to2, (w, h), flags=cv2.INTER_NEAREST) > 0
        mask1 = (np.ones((h, w), bool) if k == 0 else mask > 0)
        tex1 = texture[pad:pad + h, pad:pad + w]

        img1[mask1] = tex1[mask1]
        img2[mask2] = warped[mask2]
        label1[mask1] = k
        label2[mask2] = k
        u = m[0, 0] * xs + m[0, 1] * ys + t[0] - xs
        v = m[1, 0] * xs + m[1, 1] * ys + t[1] - ys
        flow[mask1] = np.stack([u, v], -1)[mask1]

    # Occluded: the destination leaves the frame or shows another layer.
    x2 = np.rint(xs + flow[..., 0]).astype(np.int64)
    y2 = np.rint(ys + flow[..., 1]).astype(np.int64)
    inside = (x2 >= 0) & (x2 < w) & (y2 >= 0) & (y2 < h)
    seen = np.full((h, w), -2, np.int32)
    seen[inside] = label2[y2[inside], x2[inside]]
    occluded = seen != label1
    return img1.astype(np.uint8), img2.astype(np.uint8), flow, occluded


class ToyFlowDataset(Dataset):
    """``n`` deterministic synthetic pairs: pair ``i`` is the same on every call."""

    def __init__(self, n: int, size=(192, 256), seed: int = 0, max_motion: float = 96.0,
                 objects=(2, 6), thin_prob: float = 0.3, with_occlusion: bool = False,
                 hflip_prob: float = 0.0, motion: str = "disc", fast_prob: float = 0.5,
                 object_scale: float = 1.0):
        if motion not in MOTIONS:
            raise ValueError(f"unknown motion {motion!r}; expected one of {MOTIONS}")
        self.n, self.size, self.seed = n, tuple(size), seed
        self.motion, self.fast_prob, self.object_scale = motion, fast_prob, object_scale
        self.max_motion, self.objects, self.thin_prob = max_motion, objects, thin_prob
        self.with_occlusion, self.hflip_prob = with_occlusion, hflip_prob

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, i])
        img1, img2, flow, occ = render_pair(rng, self.size, self.objects,
                                            self.max_motion, self.thin_prob, self.motion,
                                            self.fast_prob, self.object_scale)
        if self.hflip_prob and rng.random() < self.hflip_prob:
            img1, img2, occ = img1[:, ::-1], img2[:, ::-1], occ[:, ::-1]
            flow = flow[:, ::-1].copy()
            flow[..., 0] *= -1
        tensors = to_tensors(img1, img2, flow)
        if not self.with_occlusion:
            return tensors
        return (*tensors, torch.from_numpy(np.ascontiguousarray(occ)), i)


@torch.inference_mode()
def score(model, n: int = 256, size=(192, 256), max_motion: float = 96.0,
          iterations=(6, 12), main: int | None = None, batch_size: int = 8,
          workers: int = 2, device="cpu", motion: str = "disc", fast_prob: float = 0.5,
          object_scale: float = 1.0) -> dict:
    """Score a model on the validation pairs, by motion and occlusion.

    Uses the Sintel scorer, so the groups and fields are the same as there:
    ``all``, ``matched``, ``unmatched`` (occluded), and speed groups. ``main``
    is the headline iteration count (default: the model's trained count).
    """
    from .sintel import Tally, predict

    device = torch.device(device)
    main = main or model.n_iters
    iterations = tuple(sorted({*iterations, main}))
    data = ToyFlowDataset(n, size, VAL_SEED, max_motion, with_occlusion=True,
                          motion=motion, fast_prob=fast_prob, object_scale=object_scale)
    tally = Tally(device, main, iterations)
    for img1, img2, gt, occ, index in DataLoader(data, batch_size=batch_size,
                                                 num_workers=workers):
        img1, img2, gt, occ = (t.to(device) for t in (img1, img2, gt, occ))
        flows, coarse = predict(model, img1, img2, "native", iterations)
        tally.add(flows, coarse, gt, occ, [f"pair{int(j) % 8}" for j in index])
    return tally.result()
