"""Loss functions.

Ported from the original notebook (commit ``5c6674b``) with two confirmed bugs
fixed:

* ``photometric_loss`` compared ``warp(img2, flow)`` against **img2**, so it was
  minimised by zero flow and its ``img1`` argument was never read. It now
  compares against ``img1``, which is what the convention in ``ops`` implies.
* the validity mask tested pixel intensity rather than whether the sample came
  from inside the image. It now uses ``ops.in_bounds_mask``.

Because the term was degenerate, ``photo_weight`` now defaults to **0.0**.
Enabling it is experiment E1's counterpart, not the baseline.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .ops import in_bounds_mask, resize_flow, warp


def epe(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """Mean end-point error in pixels."""
    return torch.sqrt(torch.sum((pred - gt) ** 2, dim=1) + 1e-6).mean()


def ssim_map(x: torch.Tensor, y: torch.Tensor, window: int = 3) -> torch.Tensor:
    """Per-pixel SSIM between two images in ``[0, 1]``."""
    c1, c2 = 0.01**2, 0.03**2
    pad = window // 2
    mu_x = F.avg_pool2d(x, window, stride=1, padding=pad)
    mu_y = F.avg_pool2d(y, window, stride=1, padding=pad)
    mu_x2, mu_y2, mu_xy = mu_x**2, mu_y**2, mu_x * mu_y
    sig_x2 = F.avg_pool2d(x * x, window, stride=1, padding=pad) - mu_x2
    sig_y2 = F.avg_pool2d(y * y, window, stride=1, padding=pad) - mu_y2
    sig_xy = F.avg_pool2d(x * y, window, stride=1, padding=pad) - mu_xy
    ssim = ((2 * mu_xy + c1) * (2 * sig_xy + c2)) / (
        (mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2)
    )
    return ssim.clamp(0, 1)


def photometric_loss(
    img1: torch.Tensor, img2: torch.Tensor, flow: torch.Tensor, alpha: float = 0.85
) -> torch.Tensor:
    """Masked reconstruction loss ``alpha * SSIM + (1 - alpha) * Charbonnier``.

    ``flow`` maps img1 -> img2, so backward-warping ``img2`` reconstructs
    ``img1``; the warped result is compared against ``img1``. Pixels whose
    source location falls outside the image are excluded.

    Args:
        img1, img2: ``[B, 3, H, W]`` **unnormalised**, in ``[0, 1]``.
        flow: ``[B, 2, H, W]`` in pixels at this resolution.
    """
    recon = warp(img2, flow)
    valid = in_bounds_mask(flow)

    charbonnier = ((recon - img1) ** 2 + 1e-4).sqrt().mean(dim=1, keepdim=True)
    ssim_term = ((1.0 - ssim_map(recon, img1)) / 2.0).mean(dim=1, keepdim=True)
    per_pixel = alpha * ssim_term + (1.0 - alpha) * charbonnier
    return (valid * per_pixel).sum() / (valid.sum() + 1e-6)


def edge_aware_smoothness(
    flow: torch.Tensor, img: torch.Tensor, alpha: float = 150.0
) -> torch.Tensor:
    """Penalise flow gradients, down-weighted where the image has edges."""
    fd_x = (flow[:, :, :, 1:] - flow[:, :, :, :-1]).abs()
    fd_y = (flow[:, :, 1:, :] - flow[:, :, :-1, :]).abs()
    gray = img.mean(dim=1, keepdim=True)
    w_x = torch.exp(-alpha * (gray[:, :, :, 1:] - gray[:, :, :, :-1]).abs())
    w_y = torch.exp(-alpha * (gray[:, :, 1:, :] - gray[:, :, :-1, :]).abs())
    return (w_x * fd_x).mean() + (w_y * fd_y).mean()


def gradient_loss(pred: torch.Tensor, gt: torch.Tensor) -> torch.Tensor:
    """L1 between the spatial gradients of predicted and ground-truth flow."""
    dx = (pred[:, :, :, 1:] - pred[:, :, :, :-1]) - (gt[:, :, :, 1:] - gt[:, :, :, :-1])
    dy = (pred[:, :, 1:, :] - pred[:, :, :-1, :]) - (gt[:, :, 1:, :] - gt[:, :, :-1, :])
    return dx.abs().mean() + dy.abs().mean()


def sequence_loss(
    coarse_flows: list[torch.Tensor], flow_gt: torch.Tensor, gamma: float = 0.8
) -> torch.Tensor:
    """RAFT-style deep supervision over the refinement trajectory.

    Weight of iteration ``i`` of ``n`` is ``gamma ** (n - i - 1)``, so later
    (better) predictions dominate. This is the mechanism that teaches the update
    operator to converge; without it the recurrence receives gradient only
    through the final hidden state.

    Reference: ``sequence_loss`` in princeton-vl/RAFT ``train.py``.

    Args:
        coarse_flows: per-iteration flow at H/4, from ``return_coarse=True``.
        flow_gt: full-resolution ground truth ``[B, 2, H, W]``.
    """
    if not coarse_flows:
        return flow_gt.new_zeros(())
    n = len(coarse_flows)
    h, w = coarse_flows[0].shape[-2:]
    gt_coarse = resize_flow(flow_gt, h, w)
    total = flow_gt.new_zeros(())
    for i, pred in enumerate(coarse_flows):
        total = total + (gamma ** (n - i - 1)) * (pred - gt_coarse).abs().mean()
    return total


def multiscale_loss(
    pred_flows,
    flow_gt: torch.Tensor,
    img1: torch.Tensor,
    img2: torch.Tensor,
    weights=(1.00, 0.50, 0.25),
    smooth_w: float = 1e-4,
    grad_w: float = 0.02,
    photo_w: float = 0.0,
    coarse_flows: list[torch.Tensor] | None = None,
    seq_w: float = 0.0,
    seq_gamma: float = 0.8,
    sync: bool = True,
    init_flow: torch.Tensor | None = None,
    init_w: float = 0.0,
):
    """Supervised multi-scale objective.

    ``weights`` map to ``(flow_s2, flow_s1, flow_full)`` — coarse first. The
    baseline is coarse-heaviest ``(1.00, 0.50, 0.25)``; experiment E4 tests the
    reverse.

    The photometric term is applied only at the two finest scales, and only when
    ``photo_w > 0`` (it defaults to off, see module docstring).

    Args:
        img1, img2: raw ``[0, 1]`` images, **not** ImageNet-normalised.
        coarse_flows / seq_w: enable RAFT-style per-iteration supervision (E2).
        init_flow / init_w: supervise the 1/16 starting flow (``init_loss``).
        sync: return ``epe_full`` as a float, which makes the CPU wait for the
            GPU. ``False`` returns a detached tensor instead.

    Returns:
        ``(total_loss, epe_full)`` where ``epe_full`` is the mean EPE of the
        full-resolution prediction, the reported metric.
    """
    total = flow_gt.new_zeros(())
    epe_full = 0.0

    for i, (pred, w) in enumerate(zip(pred_flows, weights)):
        h, w_px = pred.shape[-2:]
        gt_r = resize_flow(flow_gt, h, w_px)
        img1_r = F.interpolate(img1, (h, w_px), mode="bilinear", align_corners=False)

        l_epe = epe(pred, gt_r)
        total = total + w * (
            l_epe
            + smooth_w * edge_aware_smoothness(pred, img1_r)
            + grad_w * gradient_loss(pred, gt_r)
        )

        if photo_w > 0 and i >= 1:
            img2_r = F.interpolate(
                img2, (h, w_px), mode="bilinear", align_corners=False
            )
            total = total + w * photo_w * photometric_loss(img1_r, img2_r, pred)

        if i == len(weights) - 1:
            epe_full = l_epe.item() if sync else l_epe.detach()

    if seq_w > 0 and coarse_flows:
        total = total + seq_w * sequence_loss(coarse_flows, flow_gt, seq_gamma)

    if init_w > 0 and init_flow is not None:
        total = total + init_w * init_loss(init_flow, flow_gt)

    return total, epe_full


def init_loss(init_flow: torch.Tensor, flow_gt: torch.Tensor) -> torch.Tensor:
    """L1 between the starting flow and the ground truth at the starting flow's size.

    In the residual design the loop detaches its running flow, so this is the
    only loss that trains the global-match branch's own layers.
    """
    gt = resize_flow(flow_gt, *init_flow.shape[-2:])
    return (init_flow.float() - gt).abs().mean()
