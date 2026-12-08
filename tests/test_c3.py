"""``c3_four_levels``: C2 with a fourth correlation level, and the same-count report.

The model code is unchanged; a fourth level is an existing setting. These tests pin
the preset, the padding the 368x496 crop needs, checkpoint safety, the speed-test
key, and the notebook's comparison of two runs at the same iteration count.
"""

from __future__ import annotations

import json
import re

import pytest
import torch

from flowww import checkpoint as ckpt_io
from flowww import iters, tune
from flowww.config import Config, preset
from flowww.evaluate import load_for_eval
from flowww.model import CostVolume, OpticalFlowNet
from test_residual import _fake_measure, _files, _ok
from test_server_run import (N, N_TRAIN, _run_notebook, _settings,  # noqa: F401
                             REPO, site)

C2_PARAMS = 4_461_357
C3_PARAMS = 4_704_628
TINY = dict(base_ch=8, max_disp=2, residual_flow=True)


def _net(levels=4, n_iters=2):
    return OpticalFlowNet(**TINY, corr_levels=levels, n_iters=n_iters)


# --- preset and size ----------------------------------------------------------------

def test_c3_differs_from_c2_only_in_its_correlation_levels():
    a, b = preset("c3_four_levels").training_recipe(), preset("c2_residual_crops").training_recipe()
    assert a.keys() == b.keys()
    assert {k for k in a if a[k] != b[k]} == {"corr_levels"}
    assert (a["corr_levels"], b["corr_levels"]) == (4, 3)
    assert preset("c3_four_levels").name == "c3_four_levels"
    assert preset("c3_four_levels").architecture()["corr_levels"] == 4


def test_the_fourth_level_adds_parameters_only_to_the_cost_volume_encoder():
    def build(name):
        c = preset(name)
        return OpticalFlowNet(c.base_ch, c.max_disp, c.n_iters, c.corr_levels, c.norm,
                              c.decoder_widths, c.residual_flow)
    c2, c3 = build("c2_residual_crops"), build("c3_four_levels")
    count = lambda m: sum(p.numel() for p in m.parameters())  # noqa: E731
    assert (count(c2), count(c3)) == (C2_PARAMS, C3_PARAMS)
    differ = {k.split(".")[0] for k, v in c3.state_dict().items()
              if v.shape != c2.state_dict()[k].shape}
    assert differ == {"cv_enc"}
    assert c3.cost_vol.out_channels == 324


# --- padding -----------------------------------------------------------------------

@pytest.mark.parametrize("h, w", [(92, 124), (96, 128), (109, 256)])
def test_four_levels_give_full_size_cost_volumes_padded_or_not(h, w):
    f1, f2 = torch.randn(2, 2, 16, h, w).unbind(0)
    out = CostVolume(4, 4)(f1, f2)
    assert out.shape == (2, 4 * 81, h, w) and torch.isfinite(out).all()


def test_without_padding_the_fourth_level_only_adds_channels():
    # 96x128 (full-size Chairs at 1/4) halves exactly three times, so levels 1-3 are
    # the 3-level volume. 92x124 (the training crop) is padded, so they differ there.
    f1, f2 = torch.randn(2, 1, 16, 96, 128).unbind(0)
    assert torch.equal(CostVolume(4, 4)(f1, f2)[:, :243], CostVolume(4, 3)(f1, f2))
    f1, f2 = torch.randn(2, 1, 16, 92, 124).unbind(0)
    four, three = CostVolume(4, 4)(f1, f2)[:, :243], CostVolume(4, 3)(f1, f2)
    assert torch.equal(four[:, :81], three[:, :81]), "level 1 is never padded"
    assert not torch.equal(four, three)


@pytest.mark.parametrize("size", [(368, 496), (384, 512), (436, 1024)])
@pytest.mark.parametrize("n", [1, 2, 6, 12])
def test_a_four_level_model_runs_at_every_input_size_and_count(size, n):
    model = _net().eval()
    a, b = torch.randn(2, 1, 3, *size).unbind(0)
    with torch.no_grad():
        out = model(a, b, n_iters=n, return_coarse=True)
    h, w = size
    assert [tuple(f.shape[-2:]) for f in out.flows] == [
        (-(-h // 4), w // 4), (-(-h // 4) * 2, w // 2), (h, w)]
    assert len(out.coarse_flows) == n
    assert all(torch.isfinite(f).all() for f in out.flows)


# --- checkpoints ---------------------------------------------------------------------

def test_a_c3_checkpoint_round_trips_and_c2_weights_cannot_load_into_it(tmp_path):
    cfg = Config(base_ch=8, max_disp=2, corr_levels=4, n_iters=2, residual_flow=True)
    model = _net().eval()
    path = ckpt_io.save(tmp_path / "c3.pt", model, epoch=1, config=cfg.to_dict())
    loaded, arch, _ = load_for_eval(str(path), torch.device("cpu"))
    assert arch["corr_levels"] == 4 and loaded.cost_vol.levels == 4
    a, b = torch.randn(2, 1, 3, 48, 64).unbind(0)
    with torch.no_grad():
        for x, y in zip(model(a, b), loaded(a, b)):
            assert torch.equal(x, y)

    c2 = ckpt_io.save(tmp_path / "c2.pt", _net(levels=3), epoch=1, config={})
    with pytest.raises(RuntimeError, match="size mismatch.*cv_enc"):
        ckpt_io.load_into(c2, _net(levels=4))
    with pytest.raises(RuntimeError, match="size mismatch.*cv_enc"):
        ckpt_io.load_into(path, _net(levels=3))


# --- speed test ---------------------------------------------------------------------

def test_c3_never_reuses_c2s_speed_test(tmp_path, monkeypatch):
    seen = []
    _fake_measure(monkeypatch, seen)
    path = tmp_path / "tuning.json"
    tune.tune(preset("c2_residual_crops", device="cpu"), str(path), 64, (48,))
    c2_key = json.loads(path.read_text())["key"]
    cfg = tune.tune(preset("c3_four_levels", device="cpu"), str(path), 64, (48,))
    assert len(seen) == 4 and seen[-1] == (48, True, 1.0, 4), "C2's result was reused"
    c3_key = json.loads(path.read_text())["key"]
    assert {k for k in c3_key if c3_key[k] != c2_key.get(k)} == {"corr_levels"}
    assert cfg.batch_size == 48 and cfg.lr == pytest.approx(3.674234614e-4)


# --- same-count comparison ---------------------------------------------------------

def _result(counts):
    """A fake ``check_counts`` result: {count: (epe, slow, fast, per_image)}."""
    final = {"epoch": 60, "trained_iterations": 6, "input_hw": [384, 512],
             "speed_ms_per_pair": {str(n): 1.0 for n in counts},
             "counts": {str(n): {"epe": epe, "fast_size": 0.9, "nonfinite": 0,
                                 "per_image": images,
                                 "stratified": {"0-4": {"epe": slow, "pixels": 5},
                                                "4-8": {"epe": 0.0, "pixels": 0},
                                                ">32": {"epe": fast, "pixels": 5}}}
                        for n, (epe, slow, fast, images) in counts.items()}}
    return {"final": final, "best": json.loads(json.dumps(final))}


def test_same_count_comparison_uses_two_decimals_and_strict_wins():
    old = _result({6: (2.0, 1.0, 10.0, [1.0, 1.0, 1.0, 1.0]),
                   12: (1.8, 1.0, 9.0, [1.0, 1.0, 1.0, 1.0])})
    new = _result({6: (1.9394, 1.0303, 9.9, [0.5, 1.0, 2.0, 0.9]),
                   12: (1.8, 1.0, 9.0, [1.0, 1.0, 1.0, 1.0])})
    assert iters.compare_runs(new, old, 6) == {
        "change": -3.03, "groups": {"0-4": 3.03, ">32": -1.0}, "wins": 2, "images": 4}
    same = iters.compare_runs(new, old, 12)
    assert same["change"] == 0.0 and same["wins"] == 0, "a tie is not a win"
    assert iters.compare_runs(old, old, 6)["wins"] == 0


def test_same_count_comparison_refuses_missing_counts_and_different_images():
    old = _result({6: (2.0, 1.0, 10.0, [1.0] * 4)})
    with pytest.raises(KeyError, match="12 iterations"):
        iters.compare_runs(old, old, 12)
    short = _result({6: (2.0, 1.0, 10.0, [1.0] * 3)})
    with pytest.raises(ValueError, match="3 and 4 images"):
        iters.compare_runs(short, old, 6)


def test_the_pair_report_says_when_there_are_no_results(tmp_path):
    report = iters.build_pair_report(str(tmp_path), "c3", "c2")
    assert "not run in this session" in report and "NO RESULTS" in report
    assert report.endswith("PAIR ITERATION REPORT END =====")


# --- the notebook --------------------------------------------------------------------

def test_run_all_trains_c3_and_compares_it_with_c2_at_each_count(
        site, tmp_path, monkeypatch, capsys):
    work = tmp_path / "work"
    small = dict(seq_weight=1.0, residual_flow=True, crop_size=(48, 64))
    c2 = (_settings(site, work, corr_levels=3, **small)
          + "EXPERIMENT = RUN_NAME = 'c2_residual_crops'\nMAX_HOURS = 6\n")
    _run_notebook(c2, REPO / "Notebooks", monkeypatch)
    capsys.readouterr()
    before = _files(work / "runs" / "c2_residual_crops")
    (work / "iters").mkdir()
    (work / "iters" / "iterations.json").write_text("C2's earlier result")

    c3 = (_settings(site, work, corr_levels=4, **small)
          + "EXPERIMENT = RUN_NAME = 'c3_four_levels'\nMAX_HOURS = 6\n"
            "COMPARE = ['c2_residual_crops']\n"
            "ITER_AGAINST = 'c2_residual_crops'\nITER_COUNTS = (6, 12)\n")
    _run_notebook(c3, REPO / "Notebooks", monkeypatch)
    out = capsys.readouterr().out
    main = out[out.index("===== FLOWWW REPORT START"):out.index("===== FLOWWW REPORT END")]
    _ok(main)
    assert '"corr_levels": 4' in main
    assert "SAME INPUT SIZE, native: c3_four_levels VS c2_residual_crops" in main
    pair = out[out.index("===== FLOWWW PAIR ITERATION REPORT START"):]
    assert re.search(r"^iterations\s+ok\s", pair, re.M), pair
    for n in (6, 12):
        assert re.search(rf"^SAME COUNT {n}: c3_four_levels VS c2_residual_crops, "
                         r"final\.pt, negative is better: EPE [+-]\d+\.\d\d%.*"
                         rf"better on \d+/{N - N_TRAIN} images$", pair, re.M), pair
    assert "## c2_residual_crops final.pt" in pair and "## c3_four_levels final.pt" in pair
    assert pair.rstrip().endswith("PAIR ITERATION REPORT END =====")
    assert sorted(p.name for p in (work / "iters_c3_four_levels").iterdir()) == [
        "c2_residual_crops.json", "c3_four_levels.json"]
    assert _files(work / "runs" / "c2_residual_crops") == before
    assert (work / "iters" / "iterations.json").read_text() == "C2's earlier result"
    assert (work / "runs" / "c3_four_levels" / "tuning.json").exists()

    _run_notebook(c3, REPO / "Notebooks", monkeypatch)
    out = capsys.readouterr().out
    assert "2/2 epochs already done" in out and "Reusing saved tuning" in out
    assert "SAME COUNT 12: c3_four_levels" in out
    assert _files(work / "runs" / "c2_residual_crops") == before


def test_a_missing_comparison_run_fails_only_the_iteration_check(
        site, tmp_path, monkeypatch, capsys):
    settings = (_settings(site, tmp_path / "work", corr_levels=4, seq_weight=1.0,
                          residual_flow=True, crop_size=(48, 64))
                + "EXPERIMENT = RUN_NAME = 'c3_four_levels'\nMAX_HOURS = 6\n"
                  "ITER_AGAINST = 'c2_residual_crops'\nITER_COUNTS = (6,)\n")
    _run_notebook(settings, REPO / "Notebooks", monkeypatch)
    out = capsys.readouterr().out
    _ok(out[out.index("===== FLOWWW REPORT START"):out.index("===== FLOWWW REPORT END")])
    pair = out[out.index("===== FLOWWW PAIR ITERATION REPORT START"):]
    assert re.search(r"^iterations\s+failed\s", pair, re.M) and "c2_residual_crops" in pair
    assert "TRACEBACK (iterations)" in pair and "NO RESULTS" in pair
