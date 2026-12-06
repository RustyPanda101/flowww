"""Training on unsquashed crops (C1) and the full-size comparison."""

from __future__ import annotations

import json
import re

import cv2
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from flowww import fullsize, runtime, tune
from flowww.config import Config, preset
from flowww.data import (FlyingChairsDataset, OpticalFlowAugmentor, discover_triplets,
                         split_triplets)
from flowww.model import CostVolume
from flowww.ops import warp
from test_server_run import (N, N_TRAIN, _config, _run_notebook, _settings,  # noqa: F401
                             REPO, data, site)


# --- pyramid alignment --------------------------------------------------------

def _row_features(h, w, channels=64):
    """Features that only match themselves near the same row."""
    freq = torch.randn(channels // 2, 1, generator=torch.Generator().manual_seed(0)) * 0.35
    phase = freq * torch.arange(h)
    rows = torch.cat([phase.cos(), phase.sin()])
    return rows[None, :, :, None].expand(1, channels, h, w).contiguous()


def _matched_row_offset(h, w, level):
    """Where each row finds its best match, in cells of ``level``; 0 is correct."""
    f = _row_features(h, w)
    corr = CostVolume(max_disp=4, levels=3)(f, f)[:, 81 * level : 81 * (level + 1)]
    by_dy = corr.reshape(1, 9, 9, h, w)[0, :, 4, :, w // 2].clamp(min=0) ** 4
    dy = torch.arange(-4.0, 5.0)[:, None]
    margin = 5 * 2**level                      # rows whose whole window is inside
    return ((by_dy * dy).sum(0) / by_dy.sum(0))[margin : h - margin]


@pytest.mark.parametrize("level", [1, 2])
@pytest.mark.parametrize("h", [109, 110, 111, 112])
def test_both_frames_stay_aligned_at_every_pyramid_level(h, level):
    """Identical frames have zero motion. 109 is Sintel's height at H/4."""
    assert _matched_row_offset(h, 64, level).abs().max() < 0.1


def _pyramid_without_padding(f1, f2, r=4, levels=3):
    """The pyramid exactly as the E5 run was trained."""
    cv = CostVolume(max_disp=r, levels=1)
    f1, f2 = F.normalize(f1, p=2, dim=1), F.normalize(f2, p=2, dim=1)
    out = [cv._single(f1, f2)]
    level2 = f2
    for _ in range(levels - 1):
        level2 = F.avg_pool2d(level2, 2, stride=2)
        level1 = F.interpolate(f1, size=level2.shape[-2:], mode="bilinear",
                               align_corners=False)
        corr = cv._single(F.normalize(level1, p=2, dim=1), level2)
        out.append(F.interpolate(corr, size=f1.shape[-2:], mode="bilinear",
                                 align_corners=False))
    return torch.cat(out, dim=1)


@pytest.mark.parametrize("h,w", [(64, 64), (92, 124), (96, 128)])
def test_sizes_divisible_by_16_are_unchanged(h, w):
    """Squashed 256x256, C1's crop and full-size Chairs, at H/4."""
    f1, f2 = torch.randn(2, 1, 16, h, w)
    assert torch.equal(CostVolume(4, levels=3)(f1, f2), _pyramid_without_padding(f1, f2))


@pytest.mark.parametrize("h,w", [(17, 30), (9, 11), (5, 6)])
def test_any_feature_size_keeps_its_shape(h, w):
    f = torch.randn(1, 8, h, w)
    assert CostVolume(2, levels=3)(f, f).shape == (1, 75, h, w)


# --- crops --------------------------------------------------------------------

def _crop(size, seed, flow_value=(10.0, 10.0), img=None, **options):
    quiet = dict(hflip_prob=0.0, color_prob=0.0, blur_prob=0.0, noise_prob=0.0)
    aug = OpticalFlowAugmentor(size, rng=np.random.default_rng(seed), **{**quiet, **options})
    if img is None:
        img = np.zeros((384, 512, 3), np.uint8)
    flow = np.full((384, 512, 2), flow_value, np.float32)
    return aug(img[0] if isinstance(img, tuple) else img,
               img[1] if isinstance(img, tuple) else img, flow)


def test_crops_are_not_squashed_and_keep_their_motion():
    scales = []
    for seed in range(200):
        img1, img2, flow = _crop((368, 496), seed)
        assert img1.shape == img2.shape == (3, 368, 496) and flow.shape == (2, 368, 496)
        u, v = flow[0, 0, 0].item() / 10, flow[1, 0, 0].item() / 10
        assert u == pytest.approx(v, rel=0.005), "x and y must be scaled equally"
        scales.append(u)
    # The same 0.7-1.0 random crop as before, now landing around full-size motion.
    assert 0.96 < min(scales) < 1.0 and 1.35 < max(scales) < 1.40
    assert 1.10 < np.mean(scales) < 1.20
    # The squashed path shrinks motion, which is what C1 is testing.
    u = [_crop(256, seed)[2][0, 0, 0].item() / 10 for seed in range(200)]
    assert max(u) < 0.72


@pytest.mark.parametrize("flips", [dict(hflip_prob=0.0), dict(hflip_prob=1.0),
                                   dict(hflip_prob=0.0, vflip_prob=1.0)])
def test_cropped_flow_still_aligns_the_frames(flips):
    rng = np.random.default_rng(0)
    img1 = cv2.resize(rng.random((24, 32, 3)).astype(np.float32), (512, 384),
                      interpolation=cv2.INTER_CUBIC)
    img1 = np.clip(img1 * 255, 0, 255).astype(np.uint8)
    dx, dy = 12, -7
    img2 = np.roll(img1, (dy, dx), axis=(0, 1))
    for seed in range(5):
        a, b, flow = _crop((368, 496), seed, (dx, dy), (img1, img2), **flips)
        inner = (..., slice(40, -40), slice(40, -40))
        error = lambda f: (warp(b[None], f[None]) - a[None])[inner].abs().mean().item()
        assert error(flow) < 0.02 < error(flow * 0)


def test_crops_work_when_the_frame_is_the_narrower_shape():
    aug = OpticalFlowAugmentor((32, 96), rng=np.random.default_rng(0))
    img = np.zeros((64, 64, 3), np.uint8)
    assert aug(img, img, np.zeros((64, 64, 2), np.float32))[0].shape == (3, 32, 96)


def test_validation_frames_are_left_at_full_size(data):
    _, val = split_triplets(discover_triplets(data["data_root"]),
                            split_file=data["split_file"])
    img, _, flow = FlyingChairsDataset(val, None, None)[0]
    half = FlyingChairsDataset(val, None, 32)[0][2]
    assert img.shape == (3, 64, 64)
    assert torch.allclose(flow.mean((1, 2)), 2 * half.mean((1, 2)))


# --- settings -----------------------------------------------------------------

def test_c1_changes_only_the_input_size_from_e5():
    e5 = preset("e5_corr_pyramid", seq_weight=0.1).training_recipe()
    c1 = preset("c1_crops").training_recipe()
    assert {k for k in c1 if c1[k] != e5[k]} == {"crop_size"}
    assert c1["crop_size"] == [368, 496]
    assert Config().train_size == (256, 256) and Config().val_resolution == 256


def test_crop_size_survives_saving_and_the_command_line(tmp_path):
    from flowww.train import build_parser

    cfg = preset("c1_crops")
    cfg.save(tmp_path / "c.json")
    loaded = Config.load(tmp_path / "c.json")
    assert loaded.train_size == (368, 496) and loaded.val_resolution is None
    assert loaded.training_recipe() == cfg.training_recipe()
    args = build_parser().parse_args(
        ["--crop-size", "368", "496", "--decoder-widths", "8", "8", "4"])
    assert args.crop_size == [368, 496] and args.decoder_widths == [8, 8, 4]


def test_a_crop_run_trains_continues_and_refuses_another_size(data, tmp_path):
    from flowww import train
    from flowww.evaluate import diagnose

    cfg = dict(crop_size=(32, 48), corr_levels=3, seq_weight=0.1, epochs=1)
    out = train.run(_config(data, tmp_path, **cfg))
    evaluation = diagnose(out["out_dir"], sweep=(1, 2))
    assert evaluation["val_epe"] == pytest.approx(out["best_val_epe"], rel=1e-5)
    pixels = sum(s["pixels"] for s in evaluation["stratified"].values())
    assert pixels == (N - N_TRAIN) * 64 * 64, "validation must be full size"
    train.run(_config(data, tmp_path, **cfg))          # finished: nothing to do
    for other in ((48, 48), None):
        with pytest.raises(ValueError, match="crop_size"):
            train.run(_config(data, tmp_path, **{**cfg, "crop_size": other}))
    with pytest.raises(ValueError, match="divisible by 4"):
        train.run(_config(data, tmp_path / "x", **{**cfg, "crop_size": (30, 48)}))


def test_runs_saved_before_crops_existed_can_still_continue(data, tmp_path):
    from flowww import train

    train.run(_config(data, tmp_path, epochs=1))
    path = tmp_path / "r" / "last.pt"
    saved = torch.load(path, weights_only=False)
    del saved["recipe"]["crop_size"]
    torch.save(saved, path)
    train.run(_config(data, tmp_path, epochs=1))


# --- speed test ---------------------------------------------------------------

def test_the_speed_test_uses_the_crop_size_and_only_the_given_batch(tmp_path, monkeypatch):
    tested = []

    def fake(cfg, device, **kw):
        tested.append((cfg.batch_size, cfg.train_size, cfg.corr_levels, cfg.seq_weight))
        return {"batch_size": cfg.batch_size, "channels_last": cfg.channels_last,
                "img_per_s": 90.0, "peak_gb": 1.0}

    monkeypatch.setattr(tune, "measure", fake)
    path = str(tmp_path / "t.json")
    cfg = tune.tune(preset("c1_crops", device="cpu"), path, 64, (48,))
    assert tested == [(48, (368, 496), 3, 0.1)] * 2
    assert cfg.batch_size == 48 and cfg.lr == pytest.approx(3.674234614e-4)
    tune.tune(preset("c1_crops", device="cpu"), path, 64, (48,))
    assert len(tested) == 2, "a repeat must reuse the saved result"

    # 60 epochs x 22,232 pairs / 90 per second = 4.1 hours.
    assert tune.check_time(cfg, path, 22232, 6) == pytest.approx(4.117, abs=0.01)
    with pytest.raises(RuntimeError, match="MAX_HOURS"):
        tune.check_time(cfg, path, 22232, 4)


def test_the_real_speed_test_step_runs_on_a_crop(monkeypatch):
    shapes, real = set(), tune.train_step

    def spy(model, batch, *args, **kw):
        shapes.update(tuple(t.shape) for t in batch)
        return real(model, batch, *args, **kw)

    monkeypatch.setattr(tune, "train_step", spy)
    cfg = Config(crop_size=(32, 48), base_ch=8, max_disp=2, n_iters=2, corr_levels=3,
                 seq_weight=0.1, batch_size=2, device="cpu")
    assert tune.measure(cfg, torch.device("cpu"), warmup=1, steps=1)["img_per_s"] > 0
    assert shapes == {(2, 3, 32, 48), (2, 2, 32, 48)}


def test_saved_speed_tests_for_squashed_runs_still_match(tmp_path, monkeypatch):
    """Otherwise repeating an old run could pick a different batch size."""
    path = tmp_path / "t.json"
    path.write_text(json.dumps({
        "key": {"gpu": "cpu", "max_batch": 64, "resolution": 256, "base_ch": 96},
        "chosen": {"batch_size": 48, "channels_last": True, "img_per_s": 344}}))
    monkeypatch.setattr(tune, "measure", lambda *a, **k: pytest.fail("measured again"))
    assert tune.tune(Config(device="cpu"), str(path), 64, (48,)).batch_size == 48


def test_shared_memory_allows_for_full_size_batches():
    pixels = 384 * 512
    for shm in (4 * 10**9, 20 * 10**9, 161 * 10**9):
        workers, prefetch = tune.loader_settings(48, 256, 28, shm, pixels)
        queued = (workers + min(workers, 4)) * (prefetch + 1) * 48 * 8 * pixels * 4
        assert workers > 0 and queued <= 0.6 * shm
    assert tune.loader_settings(48, 256, 28, 161 * 10**9, pixels) == (26, 4)


# --- full-size comparison -----------------------------------------------------

def _train(data, out_dir, name, **kw):
    from flowww import train

    return train.run(_config(data, out_dir, name=name, epochs=1, **kw))["out_dir"]


def test_full_size_scores_match_an_independent_calculation(data, tmp_path):
    from flowww.evaluate import load_for_eval
    from flowww.ops import normalize_imgs

    run = _train(data, tmp_path, "old")
    out = tmp_path / "fullsize.json"
    got = fullsize.score_runs({"old": run}, data, str(out), batch_size=3, workers=0,
                              device="cpu")["old"]["final"]
    model, _, _ = load_for_eval(f"{run}/final.pt", torch.device("cpu"))
    _, val = split_triplets(discover_triplets(data["data_root"]),
                            split_file=data["split_file"])
    # 64x64 frames shrink by Chairs' 384 -> 256 and 512 -> 256.
    errors = {"native": [], "train_scale": []}
    for img1, img2, gt in FlyingChairsDataset(val, None, None):
        a, b = normalize_imgs(img1[None]), normalize_imgs(img2[None])
        with torch.no_grad():
            native = model(a, b).final
            small = model(*(F.interpolate(x, (44, 32), mode="bilinear",
                                          align_corners=False) for x in (a, b))).final
        back = F.interpolate(small, (64, 64), mode="bilinear", align_corners=False)
        back = back * torch.tensor([64 / 32, 64 / 44]).view(1, 2, 1, 1)
        for mode, flow in (("native", native), ("train_scale", back)):
            errors[mode].append((flow - gt[None]).norm(dim=1).mean().item())
        if len(errors["native"]) == len(val):
            break
    for mode, values in errors.items():
        assert got["modes"][mode]["per_image"] == pytest.approx(values, rel=1e-3)
        assert got["modes"][mode]["epe"] == pytest.approx(np.mean(values), rel=1e-3)
    assert json.loads(out.read_text())["old"]["best"]["epoch"] == 1


def test_unfinished_runs_are_refused_and_old_results_removed(data, tmp_path):
    out = tmp_path / "fullsize.json"
    out.write_text('{"stale": {}}')
    run = tmp_path / "half"
    run.mkdir()
    for name in ("best.pt", "last.pt"):
        (run / name).touch()
    with pytest.raises(FileNotFoundError, match="final.pt"):
        fullsize.score_runs({"half": str(run)}, data, str(out))
    assert not out.exists()


def test_the_verdict_uses_final_pt_and_the_older_models_better_size():
    def checkpoint(**modes):
        return {"epoch": 1, "nonfinite": 0, "modes": {
            m: {"epe": epe, "fast_size": 0.8, "per_image": images,
                "stratified": {"0-4": {"epe": slow, "pixels": 5},
                               ">32": {"epe": fast, "pixels": 5}}}
            for m, (epe, slow, fast, images) in modes.items()}}

    decoy = checkpoint(native=(9.0, 9.0, 9.0, [9, 9, 9]),
                       train_scale=(9.0, 9.0, 9.0, [9, 9, 9]))
    scores = {
        # Better overall when squashed, but better above 32 px at full size.
        "old": {"final": checkpoint(native=(4.0, 2.0, 10.0, [0, 0, 0]),
                                    train_scale=(2.0, 1.0, 20.0, [2, 2, 2])),
                "best": decoy},
        "new": {"final": checkpoint(native=(1.5, 1.1, 8.0, [1, 1, 3]),
                                    train_scale=(0.1, 0.1, 0.1, [0, 0, 0])),
                "best": decoy}}
    text = "\n".join(runtime._fullsize_table(scores, "new"))
    assert "EPE -25.0%  0-4px +10.0%  >32px -20.0%" in text
    assert "better on 2/3 images" in text


def test_run_all_trains_on_crops_and_compares_at_full_size(site, tmp_path, monkeypatch,
                                                          capsys):
    work = tmp_path / "work"
    _run_notebook(_settings(site, work), REPO / "Notebooks", monkeypatch)
    shared = (work / "tuning.json").read_text()
    capsys.readouterr()

    crop = (_settings(site, work, crop_size=(48, 64))
            + "EXPERIMENT = RUN_NAME = 'c1_crops'\nCOMPARE = ['s0_reference']\n")
    _run_notebook(crop, REPO / "Notebooks", monkeypatch)
    out = capsys.readouterr().out
    report = out[out.index("===== FLOWWW REPORT START"):]
    for name in ("reference", "tune", "train", "evaluate", "compare"):
        assert re.search(rf"^{name}\s+ok\s", report, re.M), report
    assert "Estimated training time" in out
    assert "input 48x64 (HxW)" in report and "use full-size pixels" in report
    for row in ("s0_reference final.pt", "s0_reference best.pt", "c1_crops final.pt",
                "c1_crops (native) VS s0_reference"):
        assert row in report
    assert re.search(r"better on \d/8 images", report)
    assert (work / "tuning.json").read_text() == shared, "squashed results must be kept"

    # A run that would take too long stops before training, with a clear report.
    late = crop + "RUN_NAME = 'too_slow'\nMAX_HOURS = 0\n"
    _run_notebook(late, REPO / "Notebooks", monkeypatch)
    report = capsys.readouterr().out.split("REPORT START")[1]
    assert re.search(r"tune\s+failed", report) and "Nothing was trained" in report
    assert "too_slow: not scored yet" in report and "c1_crops final.pt" not in report


def test_run_all_stops_before_training_if_a_reference_run_is_missing(
        site, tmp_path, monkeypatch, capsys):
    settings = _settings(site, tmp_path / "work") + "COMPARE = ['e5_corr_pyramid']\n"
    _run_notebook(settings, REPO / "Notebooks", monkeypatch)
    report = capsys.readouterr().out.split("REPORT START")[1]
    assert re.search(r"reference\s+failed", report) and "no checkpoint" in report
    assert re.search(r"train\s+skipped", report)
