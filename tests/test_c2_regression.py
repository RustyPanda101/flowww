"""The released C2 checkpoint must give exactly the outputs it gave before v0.9.

``tests/data/c2_reference.pt`` was written by the v0.8.0 code (commit
``b163751``) from ``runs/c2_residual_crops/best.pt`` (sha256 ``6eb9275623ab``).
Skipped when the checkpoint is absent; it is attached to the v0.8.0 release.
"""

import os

import pytest
import torch

from flowww.evaluate import load_for_eval
from flowww.ops import normalize_imgs
from flowww.sintel import flows_by_iteration

CHECKPOINT = "runs/c2_residual_crops/best.pt"
REFERENCE = os.path.join(os.path.dirname(__file__), "data", "c2_reference.pt")


@pytest.fixture(scope="module")
def setup():
    if not os.path.exists(CHECKPOINT):
        pytest.skip(f"{CHECKPOINT} not present")
    ref = torch.load(REFERENCE)
    model, arch, _ = load_for_eval(CHECKPOINT, "cpu")
    x1, x2 = (normalize_imgs(ref[k].float() / 255) for k in ("img1", "img2"))
    return ref, model, arch, x1, x2


def test_c2_loads_as_the_design_it_was_trained_with(setup):
    _, _, arch, _, _ = setup
    assert arch["corr_mode"] == "legacy" and arch["init_mode"] == "zero"
    assert arch["loop_norm"] == arch["decoder_norm"] == "batch"
    assert arch["fb_occlusion"] is False


def test_c2_outputs_are_unchanged(setup):
    ref, model, _, x1, x2 = setup
    with torch.no_grad():
        out = model(x1, x2, n_iters=6, return_coarse=True)
    # The same torch version gives identical bits; allow for float differences
    # between versions, far below any real change.
    exact = torch.__version__ == ref["torch"]
    tol = dict(atol=0, rtol=0) if exact else dict(atol=1e-4, rtol=1e-5)
    torch.testing.assert_close(out.final, ref["final6"], **tol)
    for got, want in zip(out.coarse_flows, ref["coarse6"]):
        torch.testing.assert_close(got, want, **tol)


def test_c2_one_pass_scores_are_unchanged(setup):
    ref, model, _, x1, x2 = setup
    exact = torch.__version__ == ref["torch"]
    tol = dict(atol=0, rtol=0) if exact else dict(atol=1e-4, rtol=1e-5)
    with torch.no_grad():
        flows, _ = flows_by_iteration(model, x1, x2, tuple(ref["by_iter"]))
    for k, want in ref["by_iter"].items():
        torch.testing.assert_close(flows[k], want, **tol)
