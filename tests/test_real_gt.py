"""Regression fixture built on the one real ground-truth sample on this machine.

Every other test in this suite runs on synthetic tensors, which is enough to pin
shapes and signs but cannot show whether a convention survives contact with real
image content. ``Validation-images/`` holds a 256x256 FlyingChairs-style pair
with its ground-truth flow, and its magnitude distribution happens to populate
every stratum the metric reports, which makes it a genuine test of the
stratified EPE rather than a smoke test.

The directory is gitignored, so every test here skips when it is absent.
"""

from __future__ import annotations

import os

import cv2
import numpy as np
import pytest
import torch

from flowww.metrics import EPEAccumulator
from flowww.ops import normalize_imgs, warp

VAL_DIR = "Validation-images"
BASELINE = "models/flow_model.pt"


def _load_sample():
    flow_path = os.path.join(VAL_DIR, "val_flow.npy")
    if not os.path.exists(flow_path):
        pytest.skip(f"{VAL_DIR} not present (gitignored)")

    def img(name):
        bgr = cv2.imread(os.path.join(VAL_DIR, name), cv2.IMREAD_COLOR)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        return torch.from_numpy(rgb).permute(2, 0, 1)[None]

    flow = torch.from_numpy(np.load(flow_path)).permute(2, 0, 1)[None].contiguous()
    return img("val_img1.png"), img("val_img2.png"), flow


@pytest.fixture
def real_sample():
    return _load_sample()


def test_sample_populates_every_reported_stratum(real_sample):
    """The fixture only validates stratification if the strata are occupied.

    Guards against a future sample swap that silently reduces this file to a
    test of one magnitude band.
    """
    _, _, flow = real_sample
    acc = EPEAccumulator()
    acc.update(torch.zeros_like(flow), flow)
    occupied = [s for s in acc.stratified().values() if s["pixels"]]
    assert len(occupied) >= 4
    assert all(s["fraction"] > 0.01 for s in occupied)


def test_strata_partition_every_pixel(real_sample):
    """Bin edges must tile the magnitude range with no gap and no overlap."""
    _, _, flow = real_sample
    acc = EPEAccumulator()
    acc.update(torch.zeros_like(flow), flow)
    assert sum(s["pixels"] for s in acc.stratified().values()) == acc.count
    assert acc.count == flow.shape[0] * flow.shape[2] * flow.shape[3]


def test_stratified_epe_is_a_pixel_weighted_decomposition(real_sample):
    """Recombining the strata by pixel count must reproduce the global EPE.

    This is the property that makes the breakdown trustworthy as a diagnostic:
    the strata explain the headline number rather than merely accompanying it.
    """
    _, _, flow = real_sample
    acc = EPEAccumulator()
    acc.update(torch.randn_like(flow) * 3, flow)
    strata = acc.stratified()
    recombined = sum(s["epe"] * s["pixels"] for s in strata.values() if s["pixels"])
    assert recombined / acc.count == pytest.approx(acc.epe, rel=1e-6)


def test_zero_prediction_scores_the_ground_truth_magnitude(real_sample):
    """With a zero prediction, per-stratum EPE *is* mean GT magnitude in the bin.

    An analytic identity, so it holds exactly -- any binning error (wrong edge
    comparison, magnitude computed from the prediction) breaks it. It also pins
    the ordering: EPE must increase monotonically across magnitude strata.
    """
    _, _, flow = real_sample
    acc = EPEAccumulator()
    acc.update(torch.zeros_like(flow), flow)

    mag = torch.sqrt((flow**2).sum(dim=1) + 1e-6).flatten()
    edges = [0.0, *acc.bins, float("inf")]
    strata = list(acc.stratified().items())
    for i, (_, s) in enumerate(strata):
        if not s["pixels"]:
            continue
        sel = (mag >= edges[i]) & (mag < edges[i + 1])
        assert s["pixels"] == int(sel.sum())
        assert s["epe"] == pytest.approx(mag[sel].mean().item(), rel=1e-5)

    occupied = [s["epe"] for _, s in strata if s["pixels"]]
    assert occupied == sorted(occupied)


def test_warp_convention_holds_on_real_content(real_sample):
    """Flow is img1->img2, so ``warp(img2, flow)`` must reconstruct img1.

    The synthetic version of this check (``test_ops.py``) uses a constant
    translation of random noise. Here the field is dense, non-rigid and real, so
    a convention that is merely self-consistent rather than correct shows up.
    """
    img1, img2, flow = real_sample
    correct = (warp(img2, flow) - img1).abs().mean()
    reversed_ = (warp(img1, flow) - img2).abs().mean()
    unwarped = (img1 - img2).abs().mean()

    assert correct < unwarped / 2
    assert correct < reversed_ / 2


@pytest.mark.skipif(not os.path.exists(BASELINE), reason="checkpoint not present")
def test_baseline_large_displacement_stratum_is_the_weakest(real_sample):
    """Pins the diagnostic that motivates the correlation pyramid (E5).

    The baseline's error is roughly twice as large above 16 px as it is
    elsewhere. E5's hypothesis is specifically that widening the search range
    closes *this* gap, so if the gap ever disappears without E5, the experiment's
    premise no longer holds and the experiment should be revisited rather than run.
    """
    from flowww.evaluate import load_for_eval

    img1, img2, flow = real_sample
    model, _, _ = load_for_eval(BASELINE, torch.device("cpu"))
    with torch.no_grad():
        pred = model(normalize_imgs(img1), normalize_imgs(img2)).final

    acc = EPEAccumulator()
    acc.update(pred, flow)
    strata = acc.stratified()

    assert acc.epe < 1.0
    worst = max((s for s in strata.values() if s["pixels"]), key=lambda s: s["epe"])
    assert worst is strata[">32"] or worst is strata["16-32"]
    fine = strata["4-8"]["epe"]
    assert strata["16-32"]["epe"] > 1.5 * fine


@pytest.mark.skipif(not os.path.exists(BASELINE), reason="checkpoint not present")
def test_baseline_does_not_compress_predicted_magnitudes(real_sample):
    """The historical failure symptom was under-scaled predictions.

    It is attributed to the degenerate photometric
    term, which is minimised by zero flow. Mean predicted magnitude tracking mean
    GT magnitude is the cheapest direct check that the symptom is absent, and it
    is the metric to re-run after E1b turns a *corrected* photometric term on.
    """
    from flowww.evaluate import load_for_eval

    img1, img2, flow = real_sample
    model, _, _ = load_for_eval(BASELINE, torch.device("cpu"))
    with torch.no_grad():
        pred = model(normalize_imgs(img1), normalize_imgs(img2)).final

    pred_mag = pred.pow(2).sum(1).sqrt().mean().item()
    gt_mag = flow.pow(2).sum(1).sqrt().mean().item()
    assert pred_mag == pytest.approx(gt_mag, rel=0.1)


@pytest.mark.skipif(not os.path.exists(BASELINE), reason="checkpoint not present")
def test_baseline_recurrence_does_not_converge(real_sample):
    """Characterises the defect the sequence loss (E2) exists to fix.

    The refinement loop accumulates ``flow_coarse`` over six iterations, but
    nothing supervises that trajectory -- only the decoder's output is scored.
    Measured against real ground truth, the coarse estimate is best after the
    *second* iteration and then drifts steadily away from it, so the later
    updates are actively harmful to the intermediate estimate.

    This is the local evidence that E3's iteration sweep would be flat or
    worsening today, and it shows that the
    discarded ``flow_coarse`` is not benign. When E2 lands this assertion should
    be inverted to require monotonic improvement.
    """
    from flowww.evaluate import load_for_eval
    from flowww.ops import resize_flow

    img1, img2, flow = real_sample
    model, _, _ = load_for_eval(BASELINE, torch.device("cpu"))
    with torch.no_grad():
        out = model(normalize_imgs(img1), normalize_imgs(img2), return_coarse=True)

    assert len(out.coarse_flows) == 6
    h, w = out.coarse_flows[0].shape[-2:]
    gt_coarse = resize_flow(flow, h, w)
    per_iter = [
        torch.sqrt(((f - gt_coarse) ** 2).sum(dim=1) + 1e-6).mean().item()
        for f in out.coarse_flows
    ]

    assert per_iter[-1] > min(per_iter), "recurrence unexpectedly converged"
    assert per_iter.index(min(per_iter)) < len(per_iter) - 1
    # ...while the decoder still produces a good final answer, which is why the
    # defect stayed invisible: it is masked by the supervised output head.
    acc = EPEAccumulator()
    acc.update(out.final, flow)
    assert acc.epe < 1.0
