"""Loss invariants.

The first test in this file is the one that matters most: it fails against the
original implementation, which compared warp(img2, flow) to img2 and was
therefore minimised by zero flow.
"""

import torch

from flowww.losses import (
    epe,
    gradient_loss,
    multiscale_loss,
    photometric_loss,
    sequence_loss,
)
from flowww.ops import resize_flow


def test_photometric_loss_is_not_minimised_by_zero_flow(translated_pair):
    """REGRESSION: the original loss was minimised at flow = 0.

    With a genuine translation, the true flow must score better than no flow.
    """
    img1, img2, flow = translated_pair
    assert photometric_loss(img1, img2, flow) < photometric_loss(
        img1, img2, torch.zeros_like(flow)
    )


def test_photometric_loss_actually_reads_img1(translated_pair):
    """REGRESSION: the original ignored its img1 argument entirely."""
    img1, img2, flow = translated_pair
    other = torch.rand_like(img1)
    assert photometric_loss(img1, img2, flow) != photometric_loss(other, img2, flow)


def test_photometric_loss_minimal_for_identical_frames():
    """Identical frames under zero flow hit the Charbonnier epsilon floor.

    SSIM contributes 0, leaving (1 - alpha) * sqrt(1e-4) = 0.15 * 0.01 = 0.0015.
    """
    img = torch.rand(2, 3, 32, 32)
    loss = photometric_loss(img, img, torch.zeros(2, 2, 32, 32))
    assert loss < 2e-3, f"expected ~0.0015 epsilon floor, got {loss.item()}"


def test_photometric_loss_is_minimal_at_the_true_flow(translated_pair):
    """The true flow must beat every perturbation of it.

    Stated as a strict minimum rather than monotonic decay: on random-noise
    content any misalignment >= 1 px decorrelates equally, so intermediate
    flows carry no ordering information.
    """
    img1, img2, flow = translated_pair
    true = photometric_loss(img1, img2, flow).item()
    others = [
        photometric_loss(img1, img2, flow * s).item() for s in (0.0, 0.5, 0.75, 1.5)
    ]
    assert true < min(others), f"true={true}, perturbed={others}"


def test_photometric_loss_degrades_smoothly_on_smooth_content(smooth_translated_pair):
    """With low-frequency content the loss has a real basin around the truth."""
    img1, img2, flow = smooth_translated_pair
    losses = [
        photometric_loss(img1, img2, flow * s).item() for s in (1.0, 0.75, 0.5, 0.25, 0.0)
    ]
    assert losses == sorted(losses), f"expected monotonic degradation, got {losses}"


def test_epe_is_zero_for_exact_prediction():
    gt = torch.randn(2, 2, 16, 16)
    assert epe(gt, gt) < 1e-2


def test_epe_equals_known_displacement():
    gt = torch.zeros(1, 2, 8, 8)
    pred = torch.zeros(1, 2, 8, 8)
    pred[:, 0] = 3.0
    pred[:, 1] = 4.0
    assert abs(epe(pred, gt).item() - 5.0) < 1e-3   # 3-4-5 triangle


def test_gradient_loss_zero_for_matching_gradients():
    gt = torch.randn(1, 2, 16, 16)
    assert gradient_loss(gt + 7.0, gt) < 1e-5       # constant offset, same gradients


def test_sequence_loss_weights_later_iterations_more():
    """RAFT weighting: gamma ** (n - i - 1), so the last iteration dominates."""
    gt = torch.zeros(1, 2, 32, 32)
    good, bad = torch.zeros(1, 2, 8, 8), torch.full((1, 2, 8, 8), 4.0)

    improving = sequence_loss([bad, good], gt, gamma=0.8)
    worsening = sequence_loss([good, bad], gt, gamma=0.8)
    assert improving < worsening


def test_sequence_loss_zero_when_every_iteration_correct():
    gt = torch.full((1, 2, 32, 32), 2.0)
    coarse = [resize_flow(gt, 8, 8)] * 3
    assert sequence_loss(coarse, gt) < 1e-5


def test_sequence_loss_handles_empty_input():
    assert sequence_loss([], torch.zeros(1, 2, 8, 8)) == 0.0


def _preds(gt):
    return [resize_flow(gt, s, s) for s in (8, 16, 32)]


def test_multiscale_loss_reports_full_resolution_epe():
    gt = torch.randn(1, 2, 32, 32)
    _, e = multiscale_loss(_preds(gt), gt, torch.rand(1, 3, 32, 32),
                           torch.rand(1, 3, 32, 32))
    assert e < 1e-2, "perfect prediction should report ~0 EPE"


def test_multiscale_loss_photometric_defaults_off():
    """photo_w defaults to 0.0 because the term was degenerate."""
    gt = torch.randn(1, 2, 32, 32)
    i1, i2 = torch.rand(1, 3, 32, 32), torch.rand(1, 3, 32, 32)
    base, _ = multiscale_loss(_preds(gt), gt, i1, i2)
    on, _ = multiscale_loss(_preds(gt), gt, i1, i2, photo_w=0.25)
    assert on > base, "enabling photo_w must change the objective"


def test_multiscale_loss_sequence_term_is_opt_in():
    gt = torch.randn(1, 2, 32, 32)
    i1, i2 = torch.rand(1, 3, 32, 32), torch.rand(1, 3, 32, 32)
    coarse = [torch.zeros(1, 2, 8, 8) for _ in range(3)]
    off, _ = multiscale_loss(_preds(gt), gt, i1, i2, coarse_flows=coarse)
    on, _ = multiscale_loss(_preds(gt), gt, i1, i2, coarse_flows=coarse, seq_w=1.0)
    assert off < on


def test_multiscale_loss_backpropagates():
    gt = torch.randn(1, 2, 32, 32)
    preds = [p.clone().requires_grad_(True) for p in _preds(gt)]
    loss, _ = multiscale_loss(preds, gt, torch.rand(1, 3, 32, 32),
                              torch.rand(1, 3, 32, 32), photo_w=0.25)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in preds)
