"""Visualisation helpers.

Ported from the original notebook (commit ``5c6674b``). Output directories are
explicit parameters rather than hard-coded relative paths.

``flow_to_rgb`` and ``error_to_rgb`` follow the two colour codes used across the
optical-flow literature, so figures read the same way as RAFT's or PWC-Net's:

* flow: the Middlebury colour wheel (Baker et al., IJCV 2011). Hue is direction,
  saturation is speed, white is no motion.
* error: the KITTI 2015 log scale. Blue is accurate, red is wrong, and the
  middle of the scale is KITTI's outlier threshold (3 px and 5% of the motion).
"""

from __future__ import annotations

import os

import numpy as np
import torch


def flow_to_color(flow_hw2: np.ndarray, max_mag: float | None = None) -> np.ndarray:
    """Standard HSV flow visualisation: hue = direction, saturation = magnitude."""
    from matplotlib.colors import hsv_to_rgb

    u, v = flow_hw2[..., 0], flow_hw2[..., 1]
    mag = np.sqrt(u**2 + v**2)
    hue = (np.arctan2(v, u) / (2 * np.pi) + 0.5) % 1.0
    sat = np.clip(mag / ((max_mag or mag.max()) + 1e-6), 0, 1)
    val = np.ones_like(hue)
    return (hsv_to_rgb(np.stack([hue, sat, val], -1).astype(np.float32)) * 255).astype(
        np.uint8
    )


def make_colorwheel() -> np.ndarray:
    """The 55 Middlebury hues, ``[55, 3]`` in ``0..255``.

    Six ramps with the original segment lengths: red-yellow 15, yellow-green 6,
    green-cyan 4, cyan-blue 11, blue-magenta 13, magenta-red 6.
    """
    segments = [(15, (255, 0, 0), (255, 255, 0)), (6, (255, 255, 0), (0, 255, 0)),
                (4, (0, 255, 0), (0, 255, 255)), (11, (0, 255, 255), (0, 0, 255)),
                (13, (0, 0, 255), (255, 0, 255)), (6, (255, 0, 255), (255, 0, 0))]
    rows = []
    for n, start, end in segments:
        step = np.floor(255 * np.arange(n) / n)[:, None]
        start, end = np.array(start), np.array(end)
        # Rising channels count up from 0, falling ones down from 255.
        rows.append(np.where(start == end, start,
                             np.where(end > start, step, 255 - step)))
    return np.concatenate(rows)


def flow_to_rgb(flow_hw2: np.ndarray, max_mag: float | None = None) -> np.ndarray:
    """Middlebury colour coding of an ``[H, W, 2]`` flow, as uint8 RGB.

    ``max_mag`` sets the speed that reaches full saturation. Give two flows the
    same value (usually the ground truth's largest motion) to compare them: by
    default each flow is scaled by its own maximum, so equal colours in two
    images need not mean equal motion. Faster pixels are drawn darker.
    """
    flow = np.nan_to_num(np.asarray(flow_hw2, dtype=np.float64))
    u, v = flow[..., 0], flow[..., 1]
    mag = np.hypot(u, v)
    scale = float(mag.max()) if max_mag is None else float(max_mag)
    rad = mag / max(scale, 1e-6)

    wheel = make_colorwheel() / 255.0
    n = len(wheel)
    angle = np.arctan2(-v, -u) / np.pi                  # in [-1, 1]
    pos = (angle + 1) / 2 * (n - 1)
    k0 = np.floor(pos).astype(int)
    k1 = (k0 + 1) % n
    f = (pos - k0)[..., None]
    col = (1 - f) * wheel[k0] + f * wheel[k1]
    inside = (rad <= 1)[..., None]
    col = np.where(inside, 1 - rad[..., None] * (1 - col), col * 0.75)
    return np.floor(255 * col).astype(np.uint8)


def colorwheel_legend(size: int = 201) -> np.ndarray:
    """The colour key: a disc whose colour at each point is that motion's colour."""
    r = np.linspace(-1, 1, size)
    u, v = np.meshgrid(r, r)
    img = flow_to_rgb(np.stack([u, v], -1), max_mag=1.0)
    img[np.hypot(u, v) > 1] = 255
    return img


# KITTI 2015 devkit error colours: (low, high, RGB), on the error divided by the
# outlier threshold, so 1 is exactly "3 px and 5% of the true motion".
KITTI_ERROR_BINS = (
    (0.0, 0.0625, (49, 54, 149)), (0.0625, 0.125, (69, 117, 180)),
    (0.125, 0.25, (116, 173, 209)), (0.25, 0.5, (171, 217, 233)),
    (0.5, 1.0, (224, 243, 248)), (1.0, 2.0, (254, 224, 144)),
    (2.0, 4.0, (253, 174, 97)), (4.0, 8.0, (244, 109, 67)),
    (8.0, 16.0, (215, 48, 39)), (16.0, np.inf, (165, 0, 38)),
)


def error_to_rgb(pred_hw2: np.ndarray, gt_hw2: np.ndarray) -> np.ndarray:
    """KITTI-style error image for ``[H, W, 2]`` flows, as uint8 RGB.

    Each pixel's end-point error is divided by its outlier threshold, the smaller
    of ``err / 3 px`` and ``err / (5% of |gt|)``, and coloured on a log scale.
    """
    err = np.linalg.norm(np.asarray(pred_hw2, np.float64) - gt_hw2, axis=-1)
    gt_mag = np.linalg.norm(np.asarray(gt_hw2, np.float64), axis=-1)
    relative = np.divide(20.0 * err, gt_mag, out=np.full_like(err, np.inf),
                         where=gt_mag > 0)
    n_err = np.minimum(err / 3.0, relative)
    out = np.zeros((*err.shape, 3), np.uint8)
    for low, high, colour in KITTI_ERROR_BINS:
        out[(n_err >= low) & (n_err < high)] = colour
    return out


def _to_hw2(flow_t: torch.Tensor) -> np.ndarray:
    return flow_t.detach().permute(1, 2, 0).cpu().float().numpy()


def flow_diagnostics(img1_t, pred_flow_t, gt_flow_t, tag="epoch000",
                     out_dir="runs/diagnostics", cmap="viridis"):
    """Save a 2x3 diagnostic figure and return the mean EPE of the sample.

    Predicted and ground-truth magnitudes share a colour scale so they are
    directly comparable -- this is the plot that reveals systematic
    magnitude under-prediction.
    """
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    img = img1_t.permute(1, 2, 0).cpu().float().clamp(0, 1).numpy()
    pred, gt = _to_hw2(pred_flow_t), _to_hw2(gt_flow_t)
    pred_mag = np.sqrt((pred**2).sum(-1))
    gt_mag = np.sqrt((gt**2).sum(-1))
    epe_map = np.sqrt(((pred - gt) ** 2).sum(-1))
    vmax = float(gt_mag.max()) + 1e-6

    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    fig.suptitle(f"Flow diagnostics — {tag}", fontweight="bold")
    for a in ax.ravel():
        a.axis("off")
    ax[0, 0].imshow(img); ax[0, 0].set_title("Frame 1")
    # One colour scale for both, so the same colour means the same motion.
    ax[0, 1].imshow(flow_to_color(pred, vmax)); ax[0, 1].set_title("Predicted (HSV)")
    im = ax[0, 2].imshow(pred_mag, cmap=cmap, vmin=0, vmax=vmax)
    ax[0, 2].set_title("Predicted magnitude (px)")
    fig.colorbar(im, ax=ax[0, 2], fraction=0.046)
    im = ax[1, 0].imshow(epe_map, cmap="hot", vmin=0)
    ax[1, 0].set_title("EPE per pixel")
    fig.colorbar(im, ax=ax[1, 0], fraction=0.046)
    ax[1, 1].imshow(flow_to_color(gt, vmax)); ax[1, 1].set_title("Ground truth (HSV)")
    im = ax[1, 2].imshow(gt_mag, cmap=cmap, vmin=0, vmax=vmax)
    ax[1, 2].set_title("GT magnitude (px)")
    fig.colorbar(im, ax=ax[1, 2], fraction=0.046)

    fig.text(0.5, 0.01,
             f"mean EPE {epe_map.mean():.3f} px | GT max {gt_mag.max():.2f} | "
             f"pred max {pred_mag.max():.2f}", ha="center", color="gray")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"diagnostic_{tag}.png"), dpi=100,
                bbox_inches="tight")
    plt.close(fig)
    return float(epe_map.mean())


def magnitude_histogram(pred_flow_t, gt_flow_t, tag="epoch000",
                        out_dir="runs/histograms"):
    """Overlay predicted vs ground-truth flow-magnitude distributions."""
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)
    pred_mag = np.sqrt((_to_hw2(pred_flow_t) ** 2).sum(-1)).ravel()
    gt_mag = np.sqrt((_to_hw2(gt_flow_t) ** 2).sum(-1)).ravel()

    fig, ax = plt.subplots(figsize=(8, 4))
    bins = np.linspace(0, max(gt_mag.max(), pred_mag.max()) + 1, 60)
    ax.hist(gt_mag, bins=bins, alpha=0.6, label="GT", color="#1f77b4")
    ax.hist(pred_mag, bins=bins, alpha=0.6, label="Predicted", color="#ff7f0e")
    ax.set_xlabel("Flow magnitude (px)")
    ax.set_ylabel("Pixel count")
    ax.set_title(f"Magnitude distribution — {tag}")
    ax.legend(); ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"hist_{tag}.png"), dpi=100, bbox_inches="tight")
    plt.close(fig)
