"""Invariants for the shared tensor ops.

These pin the convention that previously disagreed between the training loss and
the inference notebook: flow is img1->img2, and backward-warping img2 by it
reconstructs img1.
"""

import torch

from flowww.ops import in_bounds_mask, normalize_imgs, resize_flow, warp


def _interior(t, m=8):
    return t[..., m:-m, m:-m]


def test_warp_of_img2_reconstructs_img1(translated_pair):
    """warp(img2, flow_1to2) == img1. The package's central convention."""
    img1, img2, flow = translated_pair
    recon = warp(img2, flow)
    assert torch.allclose(_interior(recon), _interior(img1), atol=1e-5)


def test_warping_img1_does_not_reconstruct_img2(translated_pair):
    """The opposite direction is wrong — guards against silently flipping it."""
    img1, img2, flow = translated_pair
    wrong = warp(img1, flow)
    assert not torch.allclose(_interior(wrong), _interior(img2), atol=1e-2)


def test_zero_flow_is_identity():
    img = torch.rand(2, 3, 32, 32)
    assert torch.allclose(warp(img, torch.zeros(2, 2, 32, 32)), img, atol=1e-6)


def test_flow_channel_order_is_u_then_v():
    """Channel 0 is horizontal (+x, right); channel 1 is vertical (+y, down)."""
    img = torch.zeros(1, 1, 16, 16)
    img[0, 0, 8, 8] = 1.0

    # Sampling at (x+2, y) pulls the bright pixel 2 columns to the left.
    flow_u = torch.zeros(1, 2, 16, 16)
    flow_u[:, 0] = 2.0
    assert warp(img, flow_u)[0, 0, 8, 6] == 1.0

    flow_v = torch.zeros(1, 2, 16, 16)
    flow_v[:, 1] = 2.0
    assert warp(img, flow_v)[0, 0, 6, 8] == 1.0


def test_resize_flow_preserves_physical_displacement():
    """Doubling resolution must double the pixel-valued displacement."""
    flow = torch.full((1, 2, 16, 16), 3.0)
    assert torch.allclose(resize_flow(flow, 32, 32), torch.full((1, 2, 32, 32), 6.0))
    assert torch.allclose(resize_flow(flow, 8, 8), torch.full((1, 2, 8, 8), 1.5))


def test_resize_flow_scales_axes_independently():
    flow = torch.ones(1, 2, 16, 16)
    out = resize_flow(flow, 8, 32)          # H/2, W*2
    assert torch.allclose(out[:, 0], torch.full_like(out[:, 0], 2.0))   # u by W
    assert torch.allclose(out[:, 1], torch.full_like(out[:, 1], 0.5))   # v by H


def test_resize_flow_does_not_mutate_input():
    flow = torch.ones(1, 2, 16, 16)
    resize_flow(flow, 32, 32)
    assert torch.allclose(flow, torch.ones_like(flow))


def test_in_bounds_mask_detects_out_of_frame_samples():
    """The old mask tested pixel intensity and so detected nothing."""
    flow = torch.zeros(1, 2, 10, 10)
    assert in_bounds_mask(flow).mean() == 1.0

    flow[:, 0] = 3.0            # 3 of 10 columns sample past the right edge
    assert abs(in_bounds_mask(flow).mean().item() - 0.7) < 1e-6

    flow[:, 0] = 100.0          # everything off-frame
    assert in_bounds_mask(flow).sum() == 0.0


def test_normalize_imgs_matches_imagenet_stats():
    img = torch.zeros(1, 3, 4, 4)
    out = normalize_imgs(img)
    expected = -torch.tensor([0.485, 0.456, 0.406]) / torch.tensor([0.229, 0.224, 0.225])
    assert torch.allclose(out[0, :, 0, 0], expected, atol=1e-6)
