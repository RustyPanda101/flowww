"""Visualisation helpers.

Ported from the original notebook (commit ``5c6674b``). Output directories are
explicit parameters rather than hard-coded relative paths.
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
    ax[0, 1].imshow(flow_to_color(pred)); ax[0, 1].set_title("Predicted (HSV)")
    im = ax[0, 2].imshow(pred_mag, cmap=cmap, vmin=0, vmax=vmax)
    ax[0, 2].set_title("Predicted magnitude (px)")
    fig.colorbar(im, ax=ax[0, 2], fraction=0.046)
    im = ax[1, 0].imshow(epe_map, cmap="hot", vmin=0)
    ax[1, 0].set_title("EPE per pixel")
    fig.colorbar(im, ax=ax[1, 0], fraction=0.046)
    ax[1, 1].imshow(flow_to_color(gt)); ax[1, 1].set_title("Ground truth (HSV)")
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
