"""Inference iteration count selection (flowww.iters)."""

from __future__ import annotations

import json
import re
import sys

import numpy as np
import pytest
import torch

from flowww import fullsize, iters
from flowww.data import FlyingChairsDataset, discover_triplets, split_triplets
from flowww.evaluate import load_for_eval
from flowww.ops import normalize_imgs
from test_server_run import N, REPO, _config, data, site  # noqa: F401
from test_sintel import root  # noqa: F401


def _train(data, out_dir, name="r", **kw):
    from flowww import train

    return train.run(_config(data, out_dir, name=name, epochs=1, residual_flow=True,
                             **kw))["out_dir"]


def test_every_count_matches_a_separate_run_and_the_full_size_scorer(data, tmp_path):
    run = _train(data, tmp_path)
    dev = torch.device("cpu")
    loader = iters._loader(data, batch_size=3, workers=0, device=dev)
    got = iters.score_counts(f"{run}/final.pt", loader, dev, counts=(2, 3, 4),
                             speed_batches=1)
    assert got["trained_iterations"] == 2 and list(got["counts"]) == ["2", "3", "4"]

    # The trained count gives exactly what the adoption test scored.
    ref = fullsize.score(f"{run}/final.pt", loader, dev)["modes"]["native"]
    assert got["counts"]["2"]["epe"] == pytest.approx(ref["epe"], rel=1e-6)
    assert got["counts"]["2"]["per_image"] == pytest.approx(ref["per_image"], rel=1e-6)

    # Every count equals its own forward pass with that many iterations.
    model, _, _ = load_for_eval(f"{run}/final.pt", dev)
    _, val = split_triplets(discover_triplets(data["data_root"]),
                            split_file=data["split_file"])
    errors = {n: [] for n in (2, 3, 4)}
    for i, (img1, img2, gt) in enumerate(FlyingChairsDataset(val, None, None)):
        if i == len(val):
            break
        a, b = normalize_imgs(img1[None]), normalize_imgs(img2[None])
        for n in errors:
            with torch.no_grad():
                flow = model(a, b, n_iters=n).final
            errors[n].append((flow - gt[None]).norm(dim=1).mean().item())
    for n, values in errors.items():
        c = got["counts"][str(n)]
        assert c["per_image"] == pytest.approx(values, rel=1e-3)
        assert c["epe"] == pytest.approx(np.mean(values), rel=1e-3)
        assert c["nonfinite"] == 0 and got["speed_ms_per_pair"][str(n)] > 0


def _result(epes, groups=None, wins=None, nonfinite=None, images=640):
    """A fake score: ``epes`` maps count -> EPE, the first count is the trained one."""
    base = next(iter(epes))
    counts = {}
    for n, e in epes.items():
        g = (groups or {}).get(n, e)
        better = (wins or {}).get(n, images if e < epes[base] else 0)
        per = [0.9] * better + [1.1] * (images - better) if n != base else [1.0] * images
        counts[str(n)] = {
            "epe": e, "nonfinite": (nonfinite or {}).get(n, 0), "per_image": per,
            "stratified": {k: {"epe": g if k == ">32" else e, "pixels": 10, "fraction": .2}
                           for k in ("0-4", "4-8", "8-16", "16-32", ">32")}}
    return {"trained_iterations": base, "counts": counts}


def test_the_rule_needs_a_3_percent_gain_no_worse_group_and_353_images():
    r = iters.decide(_result({6: 1.0, 8: 0.9701, 12: 0.9699}))
    assert not r["rows"]["8"]["qualifies"] and r["rows"]["8"]["change"] == -2.99
    assert r["rows"]["12"]["qualifies"] and r["chosen"] == "12"

    r = iters.decide(_result({6: 1.0, 12: 0.9}, groups={12: 1.031}))
    assert r["rows"]["12"]["checks"]["groups"] is False and r["chosen"] == "6"

    r = iters.decide(_result({6: 1.0, 12: 0.9}, wins={12: 352}))
    assert r["rows"]["12"]["checks"]["images"] is False and r["chosen"] == "6"
    assert iters.decide(_result({6: 1.0, 12: 0.9}, wins={12: 353}))["chosen"] == "12"

    r = iters.decide(_result({6: 1.0, 12: 0.9}, nonfinite={12: 1}))
    assert r["rows"]["12"]["checks"]["finite"] is False and r["chosen"] == "6"


def test_the_smallest_count_within_1_percent_of_the_best_is_chosen():
    assert iters.decide(_result({6: 1.0, 8: 0.95, 12: 0.909, 16: 0.90}))["chosen"] == "12"
    assert iters.decide(_result({6: 1.0, 8: 0.95, 12: 0.92, 16: 0.90}))["chosen"] == "16"
    assert iters.decide(_result({6: 1.0, 8: 0.90, 12: 0.95, 16: 0.96}))["chosen"] == "8"
    assert iters.decide(_result({6: 1.0, 8: 1.01, 12: 1.02}))["chosen"] == "6"


def _run_notebook(settings: str, cwd, monkeypatch) -> None:
    nb = json.loads((REPO / "Notebooks" / "iteration_check.ipynb").read_text())
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    monkeypatch.chdir(cwd)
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


def _settings(site, base, run="r"):  # noqa: F811
    return (f"BASE = {str(base)!r}\nRUN = {run!r}\nCOUNTS = (2, 3, 4)\n"
            "WORK_DIR = os.path.join(BASE, 'iters')\nREQUIRE_GPU = False\n"
            "OPTIONS = dict(batch_size=3, workers=0, device='cpu')\n"
            f"DATASET = dict(url='{site[0]}/chairs.zip', expected={N}, unzipped_bytes=0, "
            f"split_urls=('{site[0]}/split.txt',))\n")


def test_run_all_reports_a_decision_and_leaves_the_run_alone(
        site, data, tmp_path, monkeypatch, capsys):  # noqa: F811
    base = tmp_path / "flowww_run"
    run = _train(data, base / "runs")
    before = {p: p.read_bytes() for p in (base / "runs").rglob("*") if p.is_file()}
    _run_notebook(_settings(site, base), REPO / "Notebooks", monkeypatch)
    report = capsys.readouterr().out.split("===== FLOWWW ITERATION REPORT START")[1]
    for name in ("environment", "dataset", "score"):
        assert re.search(rf"^{name}\s+ok\s", report, re.M), report
    assert "## final.pt" in report and "## best.pt" in report
    assert re.search(r"^DECISION \(final\.pt\): (use [34]|keep 2) iterations", report, re.M)
    assert report.count("better on") == 4 and "ms/pair" in report
    assert report.rstrip().endswith("ITERATION REPORT END =====")
    assert before == {p: p.read_bytes() for p in (base / "runs").rglob("*") if p.is_file()}
    assert run.startswith(str(base / "runs"))


def test_a_missing_run_reports_no_results_and_the_error(
        site, data, tmp_path, monkeypatch, capsys):  # noqa: F811
    base = tmp_path / "flowww_run"
    (base / "iters").mkdir(parents=True)
    (base / "iters" / "iterations.json").write_text('{"final": "stale"}')
    _run_notebook(_settings(site, base, run="missing"), REPO / "Notebooks", monkeypatch)
    report = capsys.readouterr().out.split("===== FLOWWW ITERATION REPORT START")[1]
    assert re.search(r"^score\s+failed", report, re.M) and "no checkpoint" in report
    assert "NO RESULTS" in report and "DECISION" not in report


# --- applying a count in the tools (22.19) ------------------------------------

def test_full_size_scorer_keeps_the_trained_count_unless_told(data, tmp_path):
    from flowww import runtime

    run = _train(data, tmp_path)
    out = tmp_path / "fullsize.json"
    plain = fullsize.score_runs({"r": run}, data, str(out), batch_size=3, workers=0,
                                device="cpu")["r"]["final"]
    assert plain["iterations"] == 2 and "trained_iterations" not in plain
    four = fullsize.score_runs({"r": run}, data, str(out), batch_size=3, workers=0,
                               device="cpu", iterations={"r": 4})["r"]["final"]
    assert four["iterations"] == 4 and four["trained_iterations"] == 2

    dev = torch.device("cpu")
    loader = iters._loader(data, batch_size=3, workers=0, device=dev)
    swept = iters.score_counts(f"{run}/final.pt", loader, dev, counts=(2, 4),
                               speed_batches=1)["counts"]
    assert four["modes"]["native"]["epe"] == pytest.approx(swept["4"]["epe"], rel=1e-6)
    assert plain["modes"]["native"]["epe"] == pytest.approx(swept["2"]["epe"], rel=1e-6)

    text = "\n".join(runtime._fullsize_table({"r": {"final": four}}, "r"))
    assert "r final.pt (epoch 1, 4 iterations (trained 2)) native:" in text
    text = "\n".join(runtime._fullsize_table({"r": {"final": plain}}, "r"))
    assert "r final.pt (epoch 1) native:" in text


def test_sintel_headline_can_use_another_count_and_says_so(root, tmp_path):  # noqa: F811
    import test_sintel as ts
    from flowww import sintel
    from flowww.checkpoint import save
    from flowww.config import Config
    from flowww.model import OpticalFlowNet
    from flowww.sintel_report import build_sintel_report

    torch.manual_seed(0)
    path = tmp_path / "m.pt"
    save(path, OpticalFlowNet(**ts.SMALL, residual_flow=True), epoch=7, val_epe=1.5,
         config=Config(**ts.SMALL, resolution=32, residual_flow=True).to_dict())
    kw = dict(root=root, iterations=(1, 4), batch_size=2, workers=0, device="cpu")
    base = sintel.evaluate_sintel("m", str(path), out_dir=str(tmp_path / "a"), **kw)
    four = sintel.evaluate_sintel("m", str(path), out_dir=str(tmp_path / "b"),
                                  main_iterations=4, **kw)
    assert "trained_iterations" not in base and four["trained_iterations"] == 3
    assert four["main_iterations"] == 4
    r0, r4 = base["results"]["clean"]["native"], four["results"]["clean"]["native"]
    assert r4["epe"]["all"] == pytest.approx(r0["iter_sweep"]["4"], rel=1e-5)

    work = tmp_path / "b"
    (work / "results").mkdir(exist_ok=True)
    (work / "results" / "m.json").write_text(json.dumps(four))
    (work / "stages.json").write_text(json.dumps({"notes": [], "stages": [
        {"name": "eval_m", "status": "ok", "seconds": 1}]}))
    assert "4 iterations (trained 3)," in build_sintel_report(str(work), ["m"])


def test_video_frames_can_keep_their_own_size():
    from flowww.inference import preprocess_frame

    frame = np.random.default_rng(0).integers(0, 255, (90, 160, 3), dtype=np.uint8)
    assert preprocess_frame(frame).shape == (1, 3, 256, 256)        # unchanged default
    assert preprocess_frame(frame, 64).shape == (1, 3, 64, 64)
    assert preprocess_frame(frame, (72, 128)).shape == (1, 3, 72, 128)
    native = preprocess_frame(frame, None)
    assert native.shape == (1, 3, 90, 160)
    assert torch.allclose(native[0, :, 5, 7], torch.tensor(frame[5, 7, ::-1] / 255.0,
                                                           dtype=torch.float32))


def test_frame_size_keeps_the_aspect_ratio_only_for_crop_trained_runs(tmp_path):
    from flowww.checkpoint import save
    from flowww.config import Config
    from flowww.inference import frame_size
    from flowww.model import OpticalFlowNet

    small = dict(base_ch=8, max_disp=2, n_iters=2)
    crop, square = tmp_path / "crop.pt", tmp_path / "square.pt"
    save(crop, OpticalFlowNet(**small), epoch=1,
         config=Config(**small, crop_size=(32, 32)).to_dict())
    save(square, OpticalFlowNet(**small), epoch=1, config=Config(**small).to_dict())
    assert frame_size(str(square), 1080, 1920) == 256               # as before
    assert frame_size(str(crop), 1080, 1920) == (576, 1024)         # scaled, 16:9 kept
    assert frame_size(str(crop), 1080, 1920, max_width=None) == (1080, 1920)
    assert frame_size(str(crop), 256, 256) == (256, 256)            # never enlarged
    assert frame_size(str(crop), 436, 1024, max_width=500) == (208, 496)
    assert frame_size(str(crop), 1080, 1920, max_width=1020)[1] <= 1020
