"""Sintel evaluation, checked on a small Sintel-shaped dataset."""

from __future__ import annotations

import json
import re
import struct
import sys
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from flowww import checkpoint as ckpt_io
from flowww import prepare, sintel
from flowww.config import Config
from flowww.data import FLO_MAGIC, FlyingChairsDataset, Triplet
from flowww.model import OpticalFlowNet
from flowww.sintel_report import build_sintel_report
from test_server_run import site  # noqa: F401  (shared local web server)

REPO = Path(__file__).resolve().parents[1]
H, W = 48, 96
SCENES = {"alley_1": 4, "market_5": 3}             # frames per scene
PAIRS = sum(n - 1 for n in SCENES.values())
SMALL = dict(base_ch=8, max_disp=2, n_iters=3)


def _png(array) -> bytes:
    return cv2.imencode(".png", array)[1].tobytes()


def _write_zip(path, flip_flow=False):
    rng = np.random.default_rng(0)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        # Present in the real zip, and must not be unzipped.
        for extra in ("README.txt", "bundler/linux-x64/bundler",
                      "test/clean/x/frame_0001.png", "training/.AppleDouble/x",
                      "training/albedo/alley_1/frame_0001.png"):
            zf.writestr(extra, "x")
        for scene, frames in SCENES.items():
            coarse = rng.random((H // 8, W // 8, 3)).astype(np.float32)
            img = np.clip(cv2.resize(coarse, (W, H), interpolation=cv2.INTER_CUBIC)
                          * 255, 0, 255).astype(np.uint8)
            dx, dy = 5, 3
            for k in range(1, frames + 1):
                frame = np.roll(img, (dy * k, dx * k), axis=(0, 1))
                for render in sintel.PASSES:
                    zf.writestr(f"training/{render}/{scene}/frame_{k:04d}.png", _png(frame))
                if k == frames:
                    continue
                flow = np.full((H, W, 2), (dx, dy), np.float32) * (-1 if flip_flow else 1)
                zf.writestr(f"training/flow/{scene}/frame_{k:04d}.flo",
                            struct.pack("f", FLO_MAGIC) + struct.pack("ii", W, H)
                            + flow.tobytes())
                occluded = np.zeros((H, W), np.uint8)
                occluded[:, -8:] = occluded[-8:] = 255
                zf.writestr(f"training/occlusions/{scene}/frame_{k:04d}.png", _png(occluded))


@pytest.fixture
def root(site, tmp_path):  # noqa: F811
    url, folder, _ = site
    _write_zip(folder / "sintel.zip")
    sintel.prepare_sintel(str(tmp_path / "data"), f"{url}/sintel.zip", PAIRS, 0)
    return str(tmp_path / "data")


def _save_model(path, seed=0, **extra):
    torch.manual_seed(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    cfg = Config(**SMALL, resolution=32, **extra)
    ckpt_io.save(path, OpticalFlowNet(**SMALL), epoch=7, config=cfg.to_dict(), val_epe=1.5)
    return str(path)


# --- prediction ---------------------------------------------------------------

@pytest.mark.parametrize("residual", [False, True])
@pytest.mark.parametrize("norm", ["batch", "instance"])
@pytest.mark.parametrize("levels", [1, 3])
def test_one_long_pass_gives_the_same_flow_as_separate_runs(norm, levels, residual):
    model = OpticalFlowNet(**SMALL, norm=norm, corr_levels=levels,
                           residual_flow=residual).eval()
    a, b = torch.rand(2, 3, 48, 64), torch.rand(2, 3, 48, 64)
    with torch.no_grad():
        flows, coarse = sintel.flows_by_iteration(model, a, b, (1, 2, 5, 8))
        assert len(coarse) == 8
        for k, flow in flows.items():
            single = model(a, b, n_iters=k, return_coarse=True)
            assert torch.allclose(flow, single.final, atol=1e-5), k
            assert torch.allclose(coarse[k - 1], single.coarse_flows[-1], atol=1e-5)
    assert not model.gru._forward_hooks and not model.encoder._forward_hooks


def test_input_sizes_for_real_sintel_frames():
    assert sintel.input_size("native", 436, 1024) == (436, 1024)  # no resizing at all
    assert sintel.input_size("train_scale", 436, 1024) == (292, 512)
    assert sintel.input_size("square256", 436, 1024) == (256, 256)
    # On a Chairs-sized frame, train_scale is exactly the training size.
    assert sintel.input_size("train_scale", 384, 512) == (256, 256)
    with pytest.raises(ValueError, match="unknown mode"):
        sintel.input_size("other", 436, 1024)


def test_resized_predictions_come_back_in_full_size_pixels(monkeypatch):
    seen = []

    def fake(model, img1, img2, iterations):
        seen.append(tuple(img1.shape[-2:]))
        return {1: torch.ones(1, 2, *img1.shape[-2:])}, []

    monkeypatch.setattr(sintel, "flows_by_iteration", fake)
    img = torch.rand(1, 3, 436, 1024)
    for mode, (u, v) in {"native": (1, 1), "train_scale": (2, 436 / 292),
                         "square256": (4, 436 / 256)}.items():
        flow = sintel.predict(None, img, img, mode, (1,))[0][1]
        assert flow.shape == (1, 2, 436, 1024)
        assert torch.allclose(flow[:, 0], torch.tensor(float(u)))
        assert torch.allclose(flow[:, 1], torch.tensor(float(v)))
    assert seen == [(436, 1024), (292, 512), (256, 256)]


def test_resizing_matches_the_chairs_validation_loader(tmp_path, monkeypatch):
    """Same pixels as training sees, to within cv2's 8-bit rounding."""
    img = np.random.default_rng(1).integers(0, 256, (384, 512, 3), dtype=np.uint8)
    for k in (1, 2):
        cv2.imwrite(str(tmp_path / f"{k}.ppm"), img)
    (tmp_path / "f.flo").write_bytes(
        struct.pack("f", FLO_MAGIC) + struct.pack("ii", 512, 384)
        + np.zeros((384, 512, 2), np.float32).tobytes())
    loader = FlyingChairsDataset([Triplet("x", str(tmp_path / "1.ppm"),
                                          str(tmp_path / "2.ppm"), str(tmp_path / "f.flo"))])
    got = {}

    def fake(model, a, b, iterations):
        got["img"] = a
        return {1: torch.zeros(1, 2, *a.shape[-2:])}, []

    monkeypatch.setattr(sintel, "flows_by_iteration", fake)
    monkeypatch.setattr(sintel, "normalize_imgs", lambda x: x)
    full = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)).permute(2, 0, 1)[None] / 255
    sintel.predict(None, full, full, "train_scale", (1,))
    assert (got["img"][0] - loader[0][0]).abs().max() < 1.01 / 255


# --- scoring ------------------------------------------------------------------

def test_scores_match_an_independent_calculation():
    rng = np.random.default_rng(3)
    gt = rng.normal(0, 30, (5, 2, 16, 24)).astype(np.float32)
    pred = gt + rng.normal(0, 4, gt.shape).astype(np.float32)
    other = np.zeros_like(gt)
    occluded = rng.random((5, 16, 24)) < 0.3
    scenes = ["a", "a", "b", "b", "b"]
    coarse = [torch.zeros(5, 2, 4, 6), torch.ones(5, 2, 4, 6)]

    tally = sintel.Tally(torch.device("cpu"), 6, (6, 12))
    for s in (slice(0, 2), slice(2, 5)):  # uneven batches must not change anything
        tally.add({6: torch.from_numpy(pred[s]), 12: torch.from_numpy(other[s])},
                  [c[s] for c in coarse], torch.from_numpy(gt[s]),
                  torch.from_numpy(occluded[s]), scenes[s])
    r = tally.result()

    err = np.sqrt(((pred - gt) ** 2).sum(1))
    mag, pred_mag = np.sqrt((gt**2).sum(1)), np.sqrt((pred**2).sum(1))
    masks = {"all": mag >= 0, "matched": ~occluded, "unmatched": occluded,
             "s0-10": mag < 10, "s10-40": (mag >= 10) & (mag < 40), "s40+": mag >= 40}
    for group, mask in masks.items():
        assert r["epe"][group] == pytest.approx(err[mask].mean(), rel=1e-4)
        assert r["zero_flow_epe"][group] == pytest.approx(mag[mask].mean(), rel=1e-4)
        assert r["pixel_fraction"][group] == pytest.approx(mask.mean())
        assert r["pred_over_gt_magnitude"][group] == pytest.approx(
            pred_mag[mask].sum() / mag[mask].sum(), rel=1e-4)
    assert r["outlier_frac"][">3px"] == pytest.approx((err > 3).mean())
    assert r["iter_sweep"]["6"] == pytest.approx(r["epe"]["all"])
    assert r["iter_sweep"]["12"] == pytest.approx(mag.mean(), rel=1e-4)
    assert r["scene_epe"]["a"] == pytest.approx(err[:2].mean(), rel=1e-4)
    assert r["scene_epe"]["b"] == pytest.approx(err[2:].mean(), rel=1e-4)
    assert len(r["coarse_epe_by_iter"]) == 2 and r["nonfinite_values"] == 0


def test_empty_groups_are_reported_as_missing_not_zero():
    tally = sintel.Tally(torch.device("cpu"), 1, (1,))
    zeros = torch.zeros(1, 2, 8, 8)
    tally.add({1: zeros}, [torch.zeros(1, 2, 2, 2)], zeros,
              torch.zeros(1, 8, 8, dtype=torch.bool), ["a"])
    r = tally.result()
    assert r["epe"]["s40+"] is None and r["epe"]["unmatched"] is None
    assert r["epe"]["all"] == 0.0


# --- data ---------------------------------------------------------------------

def test_only_the_needed_folders_are_unzipped(root):
    found = {str(p.relative_to(root)).split("/")[0] for p in Path(root).iterdir()}
    assert found == {"training", "MPI-Sintel-complete.zip", "unzipped.ok", "data_check.json"}
    assert {p.name for p in (Path(root) / "training").iterdir()} == {
        "clean", "final", "flow", "occlusions"}


def test_preparing_again_needs_neither_the_zip_nor_the_network(root):
    (Path(root) / "MPI-Sintel-complete.zip").unlink()
    again = sintel.prepare_sintel(root, "http://127.0.0.1:9/x", PAIRS)
    assert again["pairs"] == PAIRS and again["scenes"] == 2


def test_missing_frames_and_wrong_counts_are_errors(root):
    with pytest.raises(RuntimeError, match="expected 99"):
        sintel.check_sintel(root, 99)
    (Path(root) / "training/final/alley_1/frame_0002.png").unlink()
    with pytest.raises(FileNotFoundError, match="frame_0002"):
        sintel.find_pairs(root)


def test_backwards_ground_truth_is_detected(site, tmp_path):  # noqa: F811
    _write_zip(site[1] / "flipped.zip", flip_flow=True)
    with pytest.raises(RuntimeError, match="does not align"):
        sintel.prepare_sintel(str(tmp_path / "d"), f"{site[0]}/flipped.zip", PAIRS, 0)


def test_a_corrupt_frame_stops_the_benchmark(root):
    """The Chairs loader replaces bad samples; a benchmark must not."""
    (Path(root) / "training/clean/alley_1/frame_0001.png").write_bytes(b"broken")
    data = sintel.SintelDataset(root, sintel.find_pairs(root), "clean")
    with pytest.raises(ValueError, match="unreadable image"):
        data[0]


# --- checkpoints, report and notebook -----------------------------------------

def test_unfinished_runs_are_refused(tmp_path):
    run = tmp_path / "run"
    with pytest.raises(FileNotFoundError):
        sintel.find_checkpoint(str(run))
    best = _save_model(run / "best.pt")
    assert sintel.find_checkpoint(str(run)) == best  # a folder holding only best.pt
    (run / "last.pt").touch()
    for path in (str(run), best):
        with pytest.raises(RuntimeError, match="not finished training"):
            sintel.find_checkpoint(path)
    (run / "final.pt").touch()
    assert sintel.find_checkpoint(str(run)) == best


def test_batch_size_does_not_change_the_scores(root, tmp_path):
    path = _save_model(tmp_path / "m.pt", channels_last=True)
    a, b = (sintel.evaluate_sintel("m", path, root, str(tmp_path / str(n)), iterations=(1, 4),
                                   batch_size=n, workers=0, device="cpu") for n in (1, 4))
    for render in sintel.PASSES:
        for mode in sintel.MODES:
            x, y = a["results"][render][mode], b["results"][render][mode]
            assert x["epe"]["all"] == pytest.approx(y["epe"]["all"], rel=1e-4)
            assert x["scene_epe"] == pytest.approx(y["scene_epe"], rel=1e-4)
            assert x["iter_sweep"]["3"] == pytest.approx(x["epe"]["all"])
            assert set(x["iter_sweep"]) == {"1", "3", "4"}


def _run_notebook(settings, monkeypatch):
    nb = json.loads((REPO / "Notebooks" / "sintel_test.ipynb").read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    monkeypatch.chdir(REPO / "Notebooks")
    monkeypatch.setattr(sys, "path", list(sys.path))
    before = {k: v for k, v in sys.modules.items() if k.split(".")[0] == "flowww"}
    ns = {"__name__": "__main__"}
    try:
        for i, source in enumerate(cells):
            exec(compile(source, f"cell{i}", "exec"), ns)
            if i == 0:
                exec(settings, ns)
    finally:
        for name in [m for m in sys.modules if m.split(".")[0] == "flowww"]:
            del sys.modules[name]
        sys.modules.update(before)


def _settings(site, tmp_path, models):  # noqa: F811
    return (f"WORK_DIR = {str(tmp_path / 'sintel')!r}\nREQUIRE_GPU = False\n"
            f"MODELS = {models!r}\n"
            "OPTIONS = dict(workers=0, batch_size=2, iterations=(1, 4))\n"
            f"DATASET = dict(url='{site[0]}/sintel.zip', expected={PAIRS}, "
            "unzipped_bytes=0)\n")


def test_run_all_compares_models_and_leaves_training_files_alone(
        site, tmp_path, monkeypatch, capsys):  # noqa: F811
    _write_zip(site[1] / "sintel.zip")
    runs = {n: tmp_path / "runs" / n for n in ("s0_reference", "e2_seqloss")}
    for seed, (name, run) in enumerate(runs.items()):
        _save_model(run / "best.pt", seed, seq_weight=0.1 * seed)
        (run / "last.pt").touch()
        (run / "final.pt").touch()
    before = {p: p.read_bytes() for p in (tmp_path / "runs").rglob("*") if p.is_file()}

    settings = _settings(site, tmp_path, {n: str(r) for n, r in runs.items()})
    _run_notebook(settings, monkeypatch)
    out = capsys.readouterr().out
    report = out[out.index("===== FLOWWW SINTEL REPORT START"):]
    for name in ("environment", "models", "dataset", "eval_s0_reference", "eval_e2_seqloss"):
        assert re.search(rf"^{name}\s+ok\s", report, re.M), report
    assert "e2_seqloss VS s0_reference" in report
    assert report.count("/2 scenes") == 6  # two passes, three input sizes
    assert "market_5" in report and "seq_weight 0.1" in report
    assert report.rstrip().endswith("SINTEL REPORT END =====")
    after = {p: p.read_bytes() for p in (tmp_path / "runs").rglob("*") if p.is_file()}
    assert before == after


def test_run_all_stops_before_downloading_if_a_run_is_unfinished(
        site, tmp_path, monkeypatch, capsys):  # noqa: F811
    run = tmp_path / "e2_seqloss"
    _save_model(run / "best.pt")
    (run / "last.pt").touch()
    _run_notebook(_settings(site, tmp_path, {"e2_seqloss": str(run)}), monkeypatch)
    report = capsys.readouterr().out.split("SINTEL REPORT START")[1]
    assert "not finished training" in report and re.search(r"dataset\s+skipped", report)
    assert not (tmp_path / "sintel" / "data").exists()


def test_the_report_hides_results_left_over_from_an_earlier_run(tmp_path):
    results = tmp_path / "results"
    results.mkdir()
    (results / "old.json").write_text(json.dumps({"would": "crash the report"}))
    (tmp_path / "stages.json").write_text(json.dumps({"notes": [], "stages": [
        {"name": "eval_old", "status": "failed", "seconds": 1, "error": "ValueError: no",
         "traceback": "Traceback: no"}]}))
    text = build_sintel_report(str(tmp_path), ["old"])
    assert "STAGE FAILED: eval_old" in text and "would" not in text
    assert (tmp_path / "report.txt").read_text() == text
