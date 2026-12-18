"""Dataset, .flo reading and augmentation.

Ported from the original notebook (commit ``5c6674b``). Baseline behaviour is
preserved by default; RAFT-style augmentations (experiment E7) are opt-in and
default to off.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

FLO_MAGIC = 202021.25
CHAIRS_SIZE = (384, 512)  # every FlyingChairs frame, as (H, W)


def read_flo(path: str) -> np.ndarray:
    """Read a Middlebury ``.flo`` file into a writable ``(H, W, 2)`` float32 array.

    The array is explicitly copied: ``np.frombuffer`` returns a read-only view,
    which makes any later in-place rescaling raise ``ValueError``.
    """
    size = os.path.getsize(path)
    if size < 12:
        raise ValueError(f"corrupt .flo (only {size} bytes): {path}")
    with open(path, "rb") as fh:
        magic = struct.unpack("f", fh.read(4))[0]
        if abs(magic - FLO_MAGIC) > 1e-3:
            raise ValueError(f"bad .flo magic {magic}: {path}")
        w, h = struct.unpack("ii", fh.read(8))
        expected = h * w * 2 * 4
        data = fh.read()
        if len(data) < expected:
            raise ValueError(f"truncated .flo ({len(data)}/{expected}): {path}")
    return np.frombuffer(data, dtype=np.float32, count=h * w * 2).reshape(h, w, 2).copy()


@dataclass(frozen=True)
class Triplet:
    base: str
    img1: str
    img2: str
    flow: str


def discover_triplets(root: str, max_samples: int | None = None, verbose: bool = True):
    """Find ``{base}_img1.ppm`` / ``_img2.ppm`` / ``_flow.flo`` triplets."""
    data_dir = os.path.join(root, "data")
    if not os.path.isdir(data_dir):
        data_dir = root
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"dataset directory not found: {root!r}")

    bases = sorted(
        f[: -len("_img1.ppm")]
        for f in os.listdir(data_dir)
        if f.endswith("_img1.ppm")
    )
    triplets = []
    for base in bases:
        paths = (
            os.path.join(data_dir, base + "_img1.ppm"),
            os.path.join(data_dir, base + "_img2.ppm"),
            os.path.join(data_dir, base + "_flow.flo"),
        )
        if all(os.path.exists(p) for p in paths):
            triplets.append(Triplet(base, *paths))
        if max_samples is not None and len(triplets) >= max_samples:
            break
    if verbose:
        print(f"Found {len(triplets):,} triplets in {data_dir}")
    return triplets


def split_triplets(triplets, val_fraction: float = 0.1, split_file: str | None = None):
    """Split into (train, val).

    If ``split_file`` points at FlyingChairs' ``FlyingChairs_train_val.txt``
    (one flag per sample, 1 = train, 2 = validation) the official split is used,
    which makes results comparable to published work. Otherwise the historical
    behaviour is reproduced: the last ``val_fraction`` of the sorted list.
    """
    if split_file:
        with open(split_file) as fh:
            flags = [int(x) for x in fh.read().split()]
        if len(flags) != len(triplets):
            raise ValueError(
                f"split file has {len(flags)} entries but {len(triplets)} triplets "
                "were discovered; they must correspond one-to-one"
            )
        train = [t for t, f in zip(triplets, flags) if f == 1]
        val = [t for t, f in zip(triplets, flags) if f == 2]
        return train, val

    n_val = int(len(triplets) * val_fraction)
    return triplets[: len(triplets) - n_val], triplets[len(triplets) - n_val :]


class OpticalFlowAugmentor:
    """Training augmentation.

    Defaults reproduce the trained baseline exactly. The RAFT-derived options
    (``eraser_prob``, ``asymmetric_color_prob``, ``vflip_prob``) default to off
    and are the subject of experiment E7.

    ``output_size`` is either a side length, which squashes the crop to a square
    (the baseline), or ``(H, W)``, which keeps the frame's proportions.
    """

    def __init__(
        self,
        output_size: int | tuple[int, int] = 256,
        hflip_prob: float = 0.5,
        vflip_prob: float = 0.0,
        color_prob: float = 0.8,
        blur_prob: float = 0.3,
        noise_prob: float = 0.5,
        eraser_prob: float = 0.0,
        asymmetric_color_prob: float = 0.0,
        min_scale: float = 0.7,
        max_scale: float = 1.0,
        rng: np.random.Generator | None = None,
    ):
        self.output_size = output_size
        self.hflip_prob = hflip_prob
        self.vflip_prob = vflip_prob
        self.color_prob = color_prob
        self.blur_prob = blur_prob
        self.noise_prob = noise_prob
        self.eraser_prob = eraser_prob
        self.asymmetric_color_prob = asymmetric_color_prob
        if not 0 < min_scale <= max_scale <= 1:
            raise ValueError(f"crop scales must satisfy 0 < min <= max <= 1, got "
                             f"{min_scale}, {max_scale}")
        self.min_scale, self.max_scale = min_scale, max_scale
        self.rng = rng or np.random.default_rng()

    def _jitter(self, img):
        alpha = self.rng.uniform(0.7, 1.3)
        beta = self.rng.uniform(-20, 20)
        return np.clip(img.astype(np.float32) * alpha + beta, 0, 255)

    def _erase(self, img):
        """RAFT's occlusion augmentation: blank 1-2 patches of img2."""
        h, w = img.shape[:2]
        mean_color = img.reshape(-1, img.shape[2]).mean(axis=0)
        for _ in range(self.rng.integers(1, 3)):
            x0, y0 = self.rng.integers(0, w), self.rng.integers(0, h)
            dx, dy = self.rng.integers(20, 60), self.rng.integers(20, 60)
            img[y0 : y0 + dy, x0 : x0 + dx] = mean_color
        return img

    def __call__(self, img1, img2, flow):
        h, w = img1.shape[:2]

        # Random crop, then resize. A square output does not preserve the source
        # aspect ratio; u and v are rescaled by different factors.
        if isinstance(self.output_size, int):
            out_h = out_w = self.output_size
            fit_h, fit_w = h, w
        else:
            # The largest area with the output's proportions, so nothing is squashed.
            out_h, out_w = self.output_size
            fit = min(h / out_h, w / out_w)
            fit_h, fit_w = out_h * fit, out_w * fit
        # A crop smaller than the output is enlarged, so motion grows by 1/scale.
        scale = self.rng.uniform(self.min_scale, self.max_scale)
        ch, cw = int(fit_h * scale), int(fit_w * scale)
        y0 = int(self.rng.integers(0, h - ch + 1))
        x0 = int(self.rng.integers(0, w - cw + 1))
        img1 = img1[y0 : y0 + ch, x0 : x0 + cw]
        img2 = img2[y0 : y0 + ch, x0 : x0 + cw]
        flow = flow[y0 : y0 + ch, x0 : x0 + cw]

        img1 = cv2.resize(img1, (out_w, out_h))
        img2 = cv2.resize(img2, (out_w, out_h))
        flow = cv2.resize(flow, (out_w, out_h))
        flow = flow * np.array([out_w / cw, out_h / ch], dtype=np.float32)

        if self.rng.random() < self.hflip_prob:
            img1, img2 = img1[:, ::-1].copy(), img2[:, ::-1].copy()
            flow = flow[:, ::-1].copy()
            flow[..., 0] *= -1
        if self.rng.random() < self.vflip_prob:
            img1, img2 = img1[::-1].copy(), img2[::-1].copy()
            flow = flow[::-1].copy()
            flow[..., 1] *= -1

        if self.rng.random() < self.color_prob:
            if self.rng.random() < self.asymmetric_color_prob:
                img1, img2 = self._jitter(img1), self._jitter(img2)
            else:
                alpha = self.rng.uniform(0.7, 1.3)
                beta = self.rng.uniform(-20, 20)
                img1 = np.clip(img1.astype(np.float32) * alpha + beta, 0, 255)
                img2 = np.clip(img2.astype(np.float32) * alpha + beta, 0, 255)

        if self.rng.random() < self.blur_prob:
            k = int(self.rng.choice([3, 5]))
            img1 = cv2.GaussianBlur(img1, (k, k), 0)
            img2 = cv2.GaussianBlur(img2, (k, k), 0)

        if self.rng.random() < self.noise_prob:
            img1 = np.clip(img1 + self.rng.standard_normal(img1.shape) * 5, 0, 255)
            img2 = np.clip(img2 + self.rng.standard_normal(img2.shape) * 5, 0, 255)

        if self.rng.random() < self.eraser_prob:
            img2 = self._erase(np.ascontiguousarray(img2, dtype=np.float32))

        return to_tensors(img1, img2, flow)


def to_tensors(img1, img2, flow):
    """HWC uint8/float -> CHW float tensors; images scaled to ``[0, 1]``."""
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1).float()
    return t(img1) / 255.0, t(img2) / 255.0, t(flow)


def seed_worker(_worker_id: int) -> None:
    """``DataLoader`` ``worker_init_fn``.

    Every worker receives a copy of the augmentor, including its generator's
    state, so without this all workers draw identical augmentations.
    """
    cv2.setNumThreads(0)  # one process per core already; avoid oversubscription
    info = get_worker_info()
    augmentor = getattr(info.dataset, "augmentor", None)
    if augmentor is not None:
        augmentor.rng = np.random.default_rng(info.seed)


class FlyingChairsDataset(Dataset):
    """FlyingChairs frame pairs with dense ground-truth flow.

    Without an augmentor (the validation path) images are resized straight to
    ``resolution`` square with the flow rescaled to match, or left at full size
    if ``resolution`` is ``None``.
    """

    def __init__(self, triplets, augmentor=None, resolution: int | None = 256):
        self.triplets = list(triplets)
        self.augmentor = augmentor
        self.resolution = resolution

    def __len__(self):
        return len(self.triplets)

    def _load(self, t: Triplet):
        img1 = cv2.imread(t.img1, cv2.IMREAD_COLOR)
        img2 = cv2.imread(t.img2, cv2.IMREAD_COLOR)
        if img1 is None or img2 is None:
            raise ValueError(f"unreadable image pair: {t.base}")
        # OpenCV loads BGR; the whole package works in RGB.
        return (
            cv2.cvtColor(img1, cv2.COLOR_BGR2RGB),
            cv2.cvtColor(img2, cv2.COLOR_BGR2RGB),
            read_flo(t.flow),
        )

    def __getitem__(self, idx):
        # Bounded linear probe; the baseline recursed and could blow the stack.
        n = len(self.triplets)
        for offset in range(n):
            t = self.triplets[(idx + offset) % n]
            try:
                img1, img2, flow = self._load(t)
                break
            except (ValueError, OSError) as exc:
                if offset == n - 1:
                    raise RuntimeError("no readable samples in dataset") from exc
                continue

        if self.augmentor is not None:
            return self.augmentor(img1, img2, flow)

        size = self.resolution
        if size is None:
            return to_tensors(img1, img2, flow)
        oh, ow = flow.shape[:2]
        img1 = cv2.resize(img1, (size, size), interpolation=cv2.INTER_LINEAR)
        img2 = cv2.resize(img2, (size, size), interpolation=cv2.INTER_LINEAR)
        flow = cv2.resize(flow, (size, size), interpolation=cv2.INTER_LINEAR)
        flow = flow * np.array([size / ow, size / oh], dtype=np.float32)
        return to_tensors(img1, img2, flow)
