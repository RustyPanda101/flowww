"""Guards that the package stays load-compatible with the trained baseline.

Skipped when the checkpoints are absent (they are gitignored and irreplaceable).
"""

import os

import pytest
import torch

from flowww.evaluate import load_for_eval

BASELINE = "models/flow_model.pt"
FINAL = "models/final_optic_flow_model.pt"


@pytest.mark.parametrize("path", [BASELINE, FINAL])
def test_legacy_checkpoint_loads_strictly(path):
    """The port must remain parameter-identical to the trained architecture."""
    if not os.path.exists(path):
        pytest.skip(f"{path} not present")
    model, arch, resolution = load_for_eval(path, torch.device("cpu"))
    assert arch["base_ch"] == 96 and arch["max_disp"] == 4
    assert resolution == 256
    n = sum(p.numel() for p in model.parameters())
    assert n == 4_245_064


def test_baseline_checkpoint_reports_its_known_score():
    """Pins the documented baseline: val EPE 1.3319 at epoch 50."""
    if not os.path.exists(BASELINE):
        pytest.skip(f"{BASELINE} not present")
    ck = torch.load(BASELINE, map_location="cpu", weights_only=False)
    assert ck["epoch"] == 50
    assert abs(ck["val_epe"] - 1.3319) < 1e-3


def test_legacy_checkpoint_produces_finite_flow():
    if not os.path.exists(BASELINE):
        pytest.skip(f"{BASELINE} not present")
    from flowww.ops import normalize_imgs
    model, _, res = load_for_eval(BASELINE, torch.device("cpu"))
    with torch.no_grad():
        out = model(normalize_imgs(torch.rand(1, 3, res, res)),
                    normalize_imgs(torch.rand(1, 3, res, res)))
    assert torch.isfinite(out.final).all()
    assert out.final.shape == (1, 2, res, res)
