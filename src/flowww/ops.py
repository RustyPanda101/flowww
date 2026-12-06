"""Pure tensor operations shared by the model, the losses and the data pipeline.

This module exists to keep ``model`` and ``losses`` from importing each other.
It has no dependencies beyond torch.

Conventions enforced throughout the package
-------------------------------------------
Flow is ``[B, 2, H, W]`` in **pixels at that tensor's own resolution**, with
channel 0 = ``u`` (positive to the right) and channel 1 = ``v`` (positive down).

Flow is defined **from frame 1 to frame 2, at frame 1's pixel locations**.
Consequently, backward-warping frame 2 by the flow reconstructs frame 1::

    warp(img2, flow_1to2) ~= img1

This single sentence resolves the warp-direction ambiguity that previously
disagreed between the training loss and the inference notebook. Every warp in
this package follows it.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# ImageNet statistics, applied at the model boundary only (never in the Dataset).
_MEAN = (0.485, 0.456, 0.406)
_STD = (0.229, 0.224, 0.225)


def sampling_grid(flow: torch.Tensor) -> torch.Tensor:
    """Return the normalised ``grid_sample`` grid implied by ``flow``.

    Args:
        flow: ``[B, 2, H, W]`` displacement in pixels at this resolution.

    Returns:
        ``[B, H, W, 2]`` grid in ``[-1, 1]``, matching ``align_corners=True``.
    """
    b, _, h, w = flow.shape
    grid_y, grid_x = torch.meshgrid(
        torch.arange(h, dtype=flow.dtype, device=flow.device),
        torch.arange(w, dtype=flow.dtype, device=flow.device),
        indexing="ij",
    )
    # align_corners=True pairs with normalisation by (W - 1) / (H - 1).
    sample_x = (grid_x.unsqueeze(0) + flow[:, 0]) / max(w - 1, 1) * 2 - 1
    sample_y = (grid_y.unsqueeze(0) + flow[:, 1]) / max(h - 1, 1) * 2 - 1
    return torch.stack([sample_x, sample_y], dim=-1)


def warp(feat: torch.Tensor, flow: torch.Tensor) -> torch.Tensor:
    """Backward-warp ``feat`` by ``flow``.

    Samples ``feat`` at ``(x + u, y + v)``. Given flow from frame 1 to frame 2,
    ``warp(feat2, flow)`` brings frame 2's features into frame 1's frame.

    Args:
        feat: ``[B, C, H, W]``.
        flow: ``[B, 2, H, W]`` in pixels at ``feat``'s resolution.
    """
    return F.grid_sample(
        feat,
        sampling_grid(flow),
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )


def in_bounds_mask(flow: torch.Tensor) -> torch.Tensor:
    """Mask of pixels whose warped source location lies inside the image.

    ``padding_mode="border"`` silently clamps out-of-bounds samples to edge
    values, so a real validity test must be computed from the sampling grid
    rather than from the warped pixel values.

    Returns:
        ``[B, 1, H, W]`` float mask, 1.0 where the sample is in bounds.
    """
    grid = sampling_grid(flow)
    inside = (grid.abs() <= 1.0).all(dim=-1)
    return inside.unsqueeze(1).to(flow.dtype)


def resize_flow(flow: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """Resize a flow field, rescaling the displacement vectors to match.

    The only correct way to change a flow field's resolution in this package.
    A bare ``F.interpolate`` leaves the vectors in the old pixel scale.
    """
    _, _, src_h, src_w = flow.shape
    out = F.interpolate(flow, size=(h, w), mode="bilinear", align_corners=False)
    # Out-of-place so the caller's tensor is never mutated.
    scale = torch.tensor(
        [w / src_w, h / src_h], dtype=out.dtype, device=out.device
    ).view(1, 2, 1, 1)
    return out * scale


def normalize_imgs(img: torch.Tensor) -> torch.Tensor:
    """Apply ImageNet normalisation to a ``[B, 3, H, W]`` image in ``[0, 1]``.

    Applied at the model boundary only. Losses receive raw ``[0, 1]`` images,
    because the photometric term needs real pixel values.
    """
    mean = torch.tensor(_MEAN, dtype=img.dtype, device=img.device).view(1, 3, 1, 1)
    std = torch.tensor(_STD, dtype=img.dtype, device=img.device).view(1, 3, 1, 1)
    return (img - mean) / std
