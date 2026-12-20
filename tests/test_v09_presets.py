"""The v0.9 presets: what each adds, and that each trains, saves and reloads."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from flowww import tune
from flowww.config import PRESETS, Config, preset
from flowww.data import OpticalFlowAugmentor
from flowww.evaluate import load_for_eval
from test_server_run import _config, data, site  # noqa: F401

STACK = {
    "p1_pyramid_norm": ("c2_residual_crops",
                        {"corr_mode", "joint_encoder", "norm", "loop_norm", "decoder_norm"}),
    "r2_range": ("p1_pyramid_norm", {"init_mode", "init_weight", "crop_scale_range"}),
    "o3_occlusion": ("r2_range", {"fb_occlusion", "fb_dropout"}),
}


@pytest.mark.parametrize("name", STACK)
def test_each_preset_adds_only_its_own_changes(name):
    base, planned = STACK[name]
    a, b = preset(base).to_dict(), preset(name).to_dict()
    changed = {k for k in a if a[k] != b[k]} - {"name"}
    assert changed == planned


def test_the_defaults_still_build_the_c2_design():
    arch = preset("c2_residual_crops").architecture()
    assert arch["corr_mode"] == "legacy" and arch["init_mode"] == "zero"
    assert arch["loop_norm"] == arch["decoder_norm"] == "batch"
    assert not arch["fb_occlusion"] and not Config().joint_encoder


@pytest.mark.parametrize("name", STACK)
def test_each_preset_trains_saves_and_reloads(name, data, tmp_path):  # noqa: F811
    from flowww import train

    fields = {k: v for k, v in PRESETS[name].items() if k != "name"}
    cfg = _config(data, tmp_path, **{**fields, "crop_size": (48, 64), "base_ch": 8,
                                     "max_disp": 2, "epochs": 2})
    out = train.run(cfg)
    assert np.isfinite(out["best_val_epe"])
    model, arch, _ = load_for_eval(str(tmp_path / "r" / "final.pt"), "cpu")
    for key in ("corr_mode", "loop_norm", "decoder_norm", "init_mode", "fb_occlusion"):
        assert arch[key] == cfg.architecture()[key]
    x = torch.rand(1, 3, 64, 64)
    assert torch.isfinite(model(x, x).final).all()


def test_no_v09_preset_reuses_c2s_speed_test(tmp_path, monkeypatch):
    keys = []

    def fake_measure(cfg, device, **_):
        return {"batch_size": cfg.batch_size, "channels_last": cfg.channels_last,
                "img_per_s": 10.0, "peak_gb": 0.0}

    monkeypatch.setattr(tune, "measure", fake_measure)
    for name in ("c2_residual_crops", *STACK):
        path = tmp_path / f"{name}.json"
        tune.tune(preset(name, device="cpu"), str(path), batches=(4,))
        keys.append(path.read_text())
    assert len(set(keys)) == len(keys)


def test_a_crop_half_the_size_doubles_the_motion():
    # The output has the frame's own shape, so the largest crop is the whole frame
    # and a scale of 0.5 enlarges a 32x48 crop to 64x96.
    aug = OpticalFlowAugmentor((64, 96), hflip_prob=0, color_prob=0, blur_prob=0,
                               noise_prob=0, min_scale=0.5, max_scale=0.5,
                               rng=np.random.default_rng(0))
    img = np.random.default_rng(1).integers(0, 255, (64, 96, 3), dtype=np.uint8)
    flow = np.full((64, 96, 2), (2.0, 1.0), np.float32)
    _, _, out = aug(img, img, flow)
    assert out.shape == (2, 64, 96)
    assert torch.allclose(out[0], torch.full_like(out[0], 4.0), atol=1e-4)
    assert torch.allclose(out[1], torch.full_like(out[1], 2.0), atol=1e-4)


def test_crop_scale_range_reaches_the_augmentor(data, tmp_path):  # noqa: F811
    from flowww.train import build_loaders

    cfg = _config(data, tmp_path, crop_size=(32, 32), crop_scale_range=(0.5, 0.6))
    loader, _ = build_loaders(cfg)
    aug = loader.dataset.augmentor
    assert (aug.min_scale, aug.max_scale) == (0.5, 0.6)


@pytest.mark.parametrize("bad", [(0.0, 1.0), (0.8, 0.7), (0.5, 1.2)])
def test_an_impossible_crop_scale_range_is_refused(bad):
    with pytest.raises(ValueError):
        OpticalFlowAugmentor((32, 32), min_scale=bad[0], max_scale=bad[1])


def test_the_coarse_start_variants_train_save_and_reload(data, tmp_path):  # noqa: F811
    from flowww import train

    fields = {k: v for k, v in PRESETS["r2_range"].items() if k != "name"}
    cfg = _config(data, tmp_path, **{**fields, "crop_size": (48, 64), "base_ch": 8,
                                     "max_disp": 2, "epochs": 1, "init_mode": "global8",
                                     "init_window": 2, "init_confidence": True,
                                     "init_margin": 0.0})
    assert np.isfinite(train.run(cfg)["best_val_epe"])
    model, arch, _ = load_for_eval(str(tmp_path / "r" / "final.pt"), "cpu")
    assert (arch["init_mode"], arch["init_window"], arch["init_confidence"]) == ("global8", 2, True)
    assert model.global_init.window == 2 and hasattr(model, "conf_enc")
    assert arch["init_margin"] == model.init_margin == 0.0
