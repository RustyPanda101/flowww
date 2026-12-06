"""The ``residual_flow`` option.

Output = enlarged running flow + decoder correction; the running flow is detached
before every iteration and kept in fp32. With the option off, nothing changes.
"""

from __future__ import annotations

import json
import re

import pytest
import torch

from flowww import checkpoint as ckpt_io
from flowww import runtime, tune
from flowww.config import Config, preset
from flowww.engine import set_seed, train_step
from flowww.evaluate import load_for_eval
from flowww.model import OpticalFlowNet
from flowww.ops import resize_flow
from test_server_run import (N, _config, _run_notebook, _settings,  # noqa: F401
                             REPO, data, site)

BASELINE_PARAMS = 4_245_064
PYRAMID_PARAMS = 4_461_357           # base_ch 96, max_disp 4, corr_levels 3
TINY = dict(base_ch=8, max_disp=2, corr_levels=3)
HEADS = ("head_s2", "head_s1", "head_full")


def _net(residual=True, n_iters=3, **kw):
    return OpticalFlowNet(**{**TINY, "n_iters": n_iters, **kw}, residual_flow=residual)


def _pair(h=48, w=80, b=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(b, 3, h, w, generator=g), torch.randn(b, 3, h, w, generator=g)


def _decoder_inputs(model, h=48, w=80, b=2):
    c = model.decoder.up1[0].in_channels
    return (torch.randn(b, c, h // 4, w // 4), torch.randn(b, c, h // 4, w // 4),
            torch.randn(b, c, h // 2, w // 2))


def _zero_heads(model):
    with torch.no_grad():
        for name in HEADS:
            head = getattr(model.decoder, name)
            head.weight.zero_()
            head.bias.zero_()


# --- 1, 2: off is unchanged, and no new parameters -------------------------------

def test_off_has_no_marker_and_decode_is_the_decoder():
    model = _net(residual=False).eval()
    assert "residual_marker" not in dict(model.named_buffers())
    assert "residual_marker" not in model.state_dict()
    baseline = OpticalFlowNet(base_ch=96, max_disp=4, n_iters=6)
    assert sum(p.numel() for p in baseline.parameters()) == BASELINE_PARAMS

    set_seed(3)
    h, s2, s1 = _decoder_inputs(model)
    flow = torch.randn(2, 2, 12, 20)
    with torch.no_grad():
        for got, want in zip(model.decode(h, flow, s2, s1), model.decoder(h, s2, s1)):
            assert torch.equal(got, want)


def test_both_designs_have_the_same_parameters():
    old = OpticalFlowNet(base_ch=96, max_disp=4, corr_levels=3)
    new = OpticalFlowNet(base_ch=96, max_disp=4, corr_levels=3, residual_flow=True)
    assert sum(p.numel() for p in new.parameters()) == PYRAMID_PARAMS
    assert sum(p.numel() for p in old.parameters()) == PYRAMID_PARAMS
    assert [n for n, _ in new.named_parameters()] == [n for n, _ in old.named_parameters()]
    extra = set(dict(new.named_buffers())) - set(dict(old.named_buffers()))
    assert extra == {"residual_marker"}
    assert "residual_marker" not in dict(new.named_parameters())


# --- 3: exact output and units ---------------------------------------------------

def test_with_zero_heads_each_output_is_the_enlarged_running_flow():
    model = _net().eval()
    _zero_heads(model)
    a, b = _pair(48, 80)
    with torch.no_grad():
        out = model(a, b, return_coarse=True)
    last = out.coarse_flows[-1]
    assert [tuple(f.shape[-2:]) for f in out.flows] == [(12, 20), (24, 40), (48, 80)]
    for flow in out.flows:
        assert torch.equal(flow, resize_flow(last, *flow.shape[-2:]))
    assert torch.equal(out.flows[0], last), "H/4 must be the running flow itself"


def test_decode_rescales_the_vectors_to_each_output_size():
    model = _net().eval()
    _zero_heads(model)
    h, s2, s1 = _decoder_inputs(model, 48, 80)
    flow = torch.tensor([1.0, -2.0]).view(1, 2, 1, 1).expand(2, 2, 12, 20)
    with torch.no_grad():
        outs = model.decode(h, flow, s2, s1)
    for out, scale in zip(outs, (1, 2, 4)):
        assert out.dtype == torch.float32
        want = torch.tensor([1.0 * scale, -2.0 * scale]).view(1, 2, 1, 1)
        assert torch.allclose(out, want.expand_as(out), atol=1e-6), scale


# --- 4, 5: detach and gradients --------------------------------------------------

@pytest.mark.parametrize("residual", [False, True])
def test_running_flows_are_cut_apart_only_in_the_residual_design(residual):
    model = _net(residual, n_iters=3).train()
    out = model(*_pair(), return_coarse=True)
    grads = torch.autograd.grad(out.coarse_flows[-1].sum(), out.coarse_flows[:2],
                                allow_unused=True)
    if residual:
        assert all(g is None for g in grads)
    else:
        assert all(g is not None and g.abs().sum() > 0 for g in grads)


def test_gradients_still_pass_between_steps_through_the_gru_state():
    model = _net(n_iters=3).train()
    states = []
    hook = model.gru.register_forward_hook(lambda m, i, out: states.append(out))
    try:
        out = model(*_pair(), return_coarse=True)
    finally:
        hook.remove()
    assert len(states) == 3
    states[0].retain_grad()
    out.coarse_flows[-1].abs().sum().backward()
    assert states[0].grad is not None and states[0].grad.abs().sum() > 0


def test_the_output_loss_alone_trains_every_parameter():
    model = _net(n_iters=2).train()
    a, b = _pair()
    gt = torch.randn(2, 2, 48, 80) * 3
    out = model(a, b)
    sum((f - resize_flow(gt, *f.shape[-2:])).norm(dim=1).mean() for f in out.flows).backward()
    missing = [n for n, p in model.named_parameters()
               if p.grad is None or not p.grad.abs().sum() > 0]
    assert not missing

    for k in range(3):
        model.zero_grad(set_to_none=True)
        f = model(a, b).flows[k]
        (f - resize_flow(gt, *f.shape[-2:])).norm(dim=1).mean().backward()
        assert model.flow_head_coarse.weight.grad.abs().sum() > 0, k


def test_one_iteration_trains_the_flow_head_only_in_the_residual_design():
    """With one step, the old design's flow head never reaches the output."""
    for residual in (False, True):
        model = _net(residual, n_iters=1).train()
        model(*_pair()).final.abs().sum().backward()
        grad = model.flow_head_coarse.weight.grad
        assert (grad is not None and grad.abs().sum() > 0) == residual


def test_a_training_step_with_the_sequence_loss_trains_the_flow_head():
    cfg = Config(**TINY, n_iters=2, residual_flow=True, seq_weight=1.0, device="cpu",
                 resolution=48)
    model = _net(n_iters=2).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cpu", enabled=False)
    batch = (torch.rand(2, 3, 48, 48), torch.rand(2, 3, 48, 48), torch.randn(2, 2, 48, 48))
    loss, epe = train_step(model, batch, opt, scaler, cfg, torch.device("cpu"))
    assert torch.isfinite(torch.tensor([loss, epe])).all()
    assert model.flow_head_coarse.weight.grad.abs().sum() > 0


# --- 6: any iteration count and size ---------------------------------------------

@pytest.mark.parametrize("size", [(48, 64), (436, 1024)])
@pytest.mark.parametrize("iters", [1, 2, 6, 12])
def test_any_iteration_count_gives_finite_flow(size, iters):
    model = _net(n_iters=6).eval()
    h, w = size
    with torch.no_grad():
        out = model(*_pair(h, w, b=1), n_iters=iters, return_coarse=True)
    assert [tuple(f.shape) for f in out.flows] == [
        (1, 2, h // 4, w // 4), (1, 2, h // 2, w // 2), (1, 2, h, w)]
    assert len(out.coarse_flows) == iters
    assert all(torch.isfinite(f).all() for f in (*out.flows, *out.coarse_flows))


# --- 8: checkpoints --------------------------------------------------------------

def _save(tmp_path, model, filename, config=None):
    return ckpt_io.save(tmp_path / filename, model, epoch=1, config=config or {})


def test_a_residual_checkpoint_round_trips_through_evaluation(tmp_path):
    cfg = Config(**TINY, n_iters=3, residual_flow=True)
    model = _net().eval()
    path = _save(tmp_path, model, "r.pt", cfg.to_dict())
    loaded, arch, _ = load_for_eval(str(path), torch.device("cpu"))
    assert arch["residual_flow"] is True and loaded.residual_flow
    a, b = _pair()
    with torch.no_grad():
        for x, y in zip(model(a, b), loaded(a, b)):
            assert torch.equal(x, y)


def test_strict_loading_fails_in_both_directions(tmp_path):
    new = _save(tmp_path, _net(True), "new.pt")
    old = _save(tmp_path, _net(False), "old.pt")
    with pytest.raises(RuntimeError, match="Unexpected key.*residual_marker"):
        ckpt_io.load_into(new, _net(False))
    with pytest.raises(RuntimeError, match="Missing key.*residual_marker"):
        ckpt_io.load_into(old, _net(True))


def test_checkpoints_without_the_field_load_as_the_old_design(tmp_path):
    cfg = Config(**TINY, n_iters=3).to_dict()
    del cfg["residual_flow"]
    _, arch, _ = load_for_eval(str(_save(tmp_path, _net(False), "a.pt", cfg)), "cpu")
    assert arch["residual_flow"] is False

    # The notebook-era format: upper-case keys and compiled parameter names.
    legacy = OpticalFlowNet(base_ch=8, max_disp=2, n_iters=2)
    torch.save({"epoch": 50, "config": {"BASE_CH": 8, "MAX_DISP": 2, "N_GRU_ITERS": 2,
                                         "RESOLUTION": 64},
                "model_state": {"_orig_mod." + k: v
                                for k, v in legacy.state_dict().items()}},
               tmp_path / "legacy.pt")
    model, arch, _ = load_for_eval(str(tmp_path / "legacy.pt"), "cpu")
    assert arch["residual_flow"] is False and not model.residual_flow


@pytest.mark.parametrize("path", ["models/flow_model.pt", "models/e2_seqloss.pt",
                                  "models/s0_reference.pt"])
def test_trained_checkpoints_load_as_the_old_design(path):
    full = REPO / path
    if not full.exists():
        pytest.skip(f"{path} not present")
    model, arch, _ = load_for_eval(str(full), "cpu")
    assert arch["residual_flow"] is False and not hasattr(model, "residual_marker")


def test_compiled_style_keys_still_load_including_the_marker(tmp_path):
    model = _net()
    with torch.no_grad():
        model.residual_marker.fill_(1.0)
    state = {"_orig_mod." + k: v for k, v in model.state_dict().items()}
    assert "_orig_mod.residual_marker" in state
    torch.save({"epoch": 1, "model_state": state, "config": {}}, tmp_path / "c.pt")
    target = _net()
    ckpt_io.load_into(tmp_path / "c.pt", target, strict=True)
    for (n, x), (_, y) in zip(model.state_dict().items(), target.state_dict().items()):
        assert torch.equal(x, y), n


# --- 9: config -------------------------------------------------------------------

def test_the_option_survives_saving_the_command_line_and_architecture(tmp_path):
    from flowww.train import build_parser

    cfg = preset("r1_residual")
    assert cfg.residual_flow is True and cfg.architecture()["residual_flow"] is True
    assert Config().residual_flow is False and Config().architecture()["residual_flow"] is False
    cfg.save(tmp_path / "c.json")
    loaded = Config.load(tmp_path / "c.json")
    assert loaded.residual_flow is True and loaded.training_recipe() == cfg.training_recipe()
    assert build_parser().parse_args(["--residual-flow", "true"]).residual_flow is True
    assert build_parser().parse_args(["--residual-flow", "false"]).residual_flow is False
    assert build_parser().parse_args([]).residual_flow is None


@pytest.mark.parametrize("new, old", [
    ("r1_residual", preset("e5_corr_pyramid", seq_weight=0.1)),
    ("c2_residual_crops", preset("c1_crops")),
])
def test_presets_differ_from_their_reference_only_in_the_planned_fields(new, old):
    a, b = preset(new).training_recipe(), old.training_recipe()
    assert a.keys() == b.keys()
    assert {k for k in a if a[k] != b[k]} == {"seq_weight", "residual_flow"}
    assert (a["seq_weight"], a["residual_flow"]) == (1.0, True)
    assert preset(new).name == new


# --- 10: resuming ----------------------------------------------------------------

def test_a_residual_run_continues_from_last_pt(data, tmp_path, monkeypatch, capsys):
    from flowww import train

    cfg = dict(residual_flow=True, seq_weight=1.0, corr_levels=3, epochs=2)
    real = train.train_epoch

    def killed(*args):
        if args[-1] == 2:
            raise KeyboardInterrupt
        return real(*args)

    monkeypatch.setattr(train, "train_epoch", killed)
    with pytest.raises(KeyboardInterrupt):
        train.run(_config(data, tmp_path, **cfg))
    monkeypatch.setattr(train, "train_epoch", real)
    out = train.run(_config(data, tmp_path, **cfg))
    assert "1/2 epochs already done" in capsys.readouterr().out
    rows = json.loads((tmp_path / "r" / "epochs.json").read_text())
    assert [e["epoch"] for e in rows] == [1, 2] and len(out["history"]["val_epe"]) == 2
    saved = torch.load(tmp_path / "r" / "final.pt", weights_only=False)
    assert "residual_marker" in saved["model_state"]
    assert saved["config"]["residual_flow"] is True


def test_old_recipes_resume_only_with_the_option_off(data, tmp_path):
    from flowww import train

    train.run(_config(data, tmp_path, epochs=1))
    path = tmp_path / "r" / "last.pt"
    saved = torch.load(path, weights_only=False)
    del saved["recipe"]["residual_flow"]
    torch.save(saved, path)
    train.run(_config(data, tmp_path, epochs=1))                 # off: allowed
    # On: refused, by the missing marker (strict load) or by the recipe check.
    with pytest.raises((RuntimeError, ValueError), match="residual"):
        train.run(_config(data, tmp_path, epochs=1, residual_flow=True))
    with pytest.raises(ValueError, match="residual_flow"):
        train.check_same_run(_config(data, tmp_path, epochs=1, residual_flow=True),
                             saved, saved["steps_per_epoch"], str(path))
    train.check_same_run(_config(data, tmp_path, epochs=1), saved,
                         saved["steps_per_epoch"], str(path))


# --- 11: speed test --------------------------------------------------------------

def _fake_measure(monkeypatch, seen):
    def fake(cfg, device, **kw):
        seen.append((cfg.batch_size, cfg.residual_flow, cfg.seq_weight, cfg.corr_levels))
        return {"batch_size": cfg.batch_size, "channels_last": cfg.channels_last,
                "img_per_s": 240.0, "peak_gb": 1.0}
    monkeypatch.setattr(tune, "measure", fake)


def test_the_speed_test_never_reuses_another_models_result(tmp_path, monkeypatch):
    seen = []
    _fake_measure(monkeypatch, seen)
    shared = tmp_path / "tuning.json"
    old_key = {"gpu": "cpu", "max_batch": 64, "resolution": 256, "base_ch": 96}
    shared.write_text(json.dumps({"key": old_key, "chosen": {
        "batch_size": 48, "channels_last": True, "img_per_s": 344}}))

    cfg = tune.tune(preset("r1_residual", device="cpu"), str(shared), 64, (48,))
    assert seen == [(48, True, 1.0, 3)] * 2, "a shared result must not be reused"
    assert cfg.batch_size == 48 and cfg.lr == pytest.approx(3.674234614e-4)
    key = json.loads(shared.read_text())["key"]
    assert key == {**old_key, "residual_flow": True, "corr_levels": 3, "n_iters": 6,
                   "seq_weight": 1.0, "batches": [48]}
    tune.tune(preset("r1_residual", device="cpu"), str(shared), 64, (48,))
    assert len(seen) == 2, "its own result is reused"

    c2 = tmp_path / "c2.json"
    tune.tune(preset("c2_residual_crops", device="cpu"), str(c2), 64, (48,))
    assert json.loads(c2.read_text())["key"] == {
        **old_key, "crop_size": [368, 496], "corr_levels": 3, "n_iters": 6,
        "batches": [48], "residual_flow": True, "seq_weight": 1.0}


def test_speed_test_keys_for_old_runs_are_unchanged(tmp_path, monkeypatch):
    _fake_measure(monkeypatch, [])
    base = {"gpu": "cpu", "max_batch": 64, "resolution": 256, "base_ch": 96}
    for cfg, extra in (
            (Config(device="cpu"), {}),
            (preset("e5_corr_pyramid", seq_weight=0.1, device="cpu"), {}),
            (preset("c1_crops", device="cpu"), {"crop_size": [368, 496], "corr_levels": 3,
                                                "n_iters": 6, "batches": [48]})):
        path = tmp_path / f"{cfg.name}.json"
        tune.tune(cfg, str(path), 64, (48,))
        assert json.loads(path.read_text())["key"] == {**base, **extra}


def test_the_real_speed_test_step_runs_the_residual_model(monkeypatch):
    seen, real = [], tune.train_step

    def spy(model, batch, optimizer, scaler, cfg, *args, **kw):
        seen.append((model.residual_flow, cfg.seq_weight))
        return real(model, batch, optimizer, scaler, cfg, *args, **kw)

    monkeypatch.setattr(tune, "train_step", spy)
    cfg = preset("r1_residual", resolution=32, base_ch=8, max_disp=2, n_iters=2,
                 batch_size=2, device="cpu")
    assert tune.measure(cfg, torch.device("cpu"), warmup=1, steps=1)["img_per_s"] > 0
    assert seen and set(seen) == {(True, 1.0)}


# --- 12: report ------------------------------------------------------------------

def _checkpoint(**modes):
    return {"epoch": 1, "nonfinite": 0, "modes": {
        m: {"epe": epe, "fast_size": 0.8, "per_image": images,
            "stratified": {"0-4": {"epe": slow, "pixels": 5},
                           ">32": {"epe": fast, "pixels": 5}}}
        for m, (epe, slow, fast, images) in modes.items()}}


def test_same_size_lines_compare_like_with_like_using_final_pt():
    decoy = _checkpoint(native=(0.01, 0.01, 0.01, [0.0] * 4),
                        train_scale=(0.01, 0.01, 0.01, [0.0] * 4))
    scores = {
        "e5": {"final": _checkpoint(native=(2.0, 1.0, 10.0, [1.0, 1.0, 1.0, 1.0]),
                                    train_scale=(1.0, 2.0, 20.0, [2.0, 2.0, 2.0, 2.0])),
               "best": decoy},
        "flat": {"final": _checkpoint(native=(3.0, 3.0, 3.0, [3.0] * 4)), "best": decoy},
        "r1": {"final": _checkpoint(native=(1.9394, 1.0303, 9.9, [0.5, 1.0, 2.0, 0.9]),
                                    train_scale=(1.03, 1.9, 21.0, [1.0, 3.0, 2.5, 2.0])),
               "best": _checkpoint(native=(9.0, 9.0, 9.0, [9.0] * 4),
                                   train_scale=(9.0, 9.0, 9.0, [9.0] * 4))}}
    lines = runtime._fullsize_table(scores, "r1")
    same = [line for line in lines if line.startswith("SAME INPUT SIZE")]
    assert same == [
        "SAME INPUT SIZE, native: r1 VS e5, final.pt, negative is better: "
        "EPE -3.03%  0-4px +3.03%  >32px -1.00%; better on 2/4 images",
        "SAME INPUT SIZE, train_scale: r1 VS e5, final.pt, negative is better: "
        "EPE +3.00%  0-4px -5.00%  >32px +5.00%; better on 1/4 images",
        "SAME INPUT SIZE, native: r1 VS flat, final.pt, negative is better: "
        "EPE -35.35%  0-4px -65.66%  >32px +230.00%; better on 4/4 images",
    ]  # ties are not wins; "flat" has no train_scale, so that line is skipped
    # The older line is unchanged: native against the other model's better size.
    old = [line for line in lines if line.startswith("r1 (native) VS e5")]
    assert old == ["r1 (native) VS e5 (its better input size for each number), "
                   "final.pt, negative is better: EPE +93.9%  0-4px +3.0%  >32px -1.0%\n"
                   "  better on 3/4 images"]


# --- 13: the notebook ------------------------------------------------------------

def _files(folder):
    return {p.relative_to(folder): p.read_bytes() for p in sorted(folder.rglob("*"))
            if p.is_file()}


def _ok(report, names=("environment", "dataset", "reference", "tune", "train",
                       "evaluate", "compare")):
    for name in names:
        assert re.search(rf"^{name}\s+ok\s", report, re.M), report


def test_run_all_trains_residual_runs_squashed_and_on_crops(site, tmp_path, monkeypatch,
                                                            capsys):
    work = tmp_path / "work"
    _run_notebook(_settings(site, work), REPO / "Notebooks", monkeypatch)
    shared = (work / "tuning.json").read_text()
    s0 = _files(work / "runs" / "s0_reference")
    capsys.readouterr()

    squashed = (_settings(site, work, corr_levels=3, seq_weight=1.0, residual_flow=True)
                + "EXPERIMENT = RUN_NAME = 'r1_residual'\nCOMPARE = ['s0_reference']\n")
    _run_notebook(squashed, REPO / "Notebooks", monkeypatch)
    out = capsys.readouterr().out
    report = out[out.index("===== FLOWWW REPORT START"):]
    _ok(report)
    assert '"residual_flow": true' in report and '"seq_weight": 1.0' in report
    for mode in ("native", "train_scale"):
        assert f"SAME INPUT SIZE, {mode}: r1_residual VS s0_reference" in report
    assert (work / "runs" / "r1_residual" / "tuning.json").exists()
    assert (work / "tuning.json").read_text() == shared, "the shared result must be kept"
    assert _files(work / "runs" / "s0_reference") == s0

    _run_notebook(squashed, REPO / "Notebooks", monkeypatch)
    out = capsys.readouterr().out
    assert "2/2 epochs already done" in out and "Reusing saved tuning" in out
    r1 = _files(work / "runs" / "r1_residual")

    crops = (_settings(site, work, corr_levels=3, seq_weight=1.0, residual_flow=True,
                       crop_size=(48, 64))
             + "EXPERIMENT = RUN_NAME = 'c2_residual_crops'\n"
               "COMPARE = ['s0_reference', 'r1_residual']\nMAX_HOURS = 6\n")
    _run_notebook(crops, REPO / "Notebooks", monkeypatch)
    out = capsys.readouterr().out
    report = out[out.index("===== FLOWWW REPORT START"):]
    _ok(report)
    assert "input 48x64 (HxW)" in report
    for other in ("s0_reference", "r1_residual"):
        assert f"SAME INPUT SIZE, native: c2_residual_crops VS {other}" in report
    assert (work / "tuning.json").read_text() == shared
    assert _files(work / "runs" / "s0_reference") == s0
    r1_after = _files(work / "runs" / "r1_residual")
    assert r1_after == r1, "scoring must not change an earlier run"


def test_a_squashed_residual_run_stops_if_its_batch_size_does_not_fit(
        site, tmp_path, monkeypatch, capsys):
    settings = (_settings(site, tmp_path / "work", corr_levels=3, seq_weight=1.0,
                          residual_flow=True)
                + "EXPERIMENT = RUN_NAME = 'r1_residual'\n")
    # Batch 4 runs out of memory, so the speed test falls back to batch 2.
    patch = ("import flowww.tune as _t\n_real = _t.measure\n"
             "def _oom(cfg, device, **kw):\n"
             "    if cfg.batch_size == 4:\n"
             "        return {'batch_size': 4, 'channels_last': cfg.channels_last, "
             "'oom': True}\n"
             "    return _real(cfg, device, **kw)\n"
             "_t.measure = _oom\n")
    _run_notebook(settings, REPO / "Notebooks", monkeypatch, patch=patch)
    report = capsys.readouterr().out.split("REPORT START")[1]
    assert re.search(r"tune\s+failed", report) and "do not fit on this GPU" in report
    assert re.search(r"train\s+skipped", report)


# --- 14: mixed precision (needs a CUDA GPU) ----------------------------------------

@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_mixed_precision_keeps_the_residual_flow_in_fp32():
    device = torch.device("cuda")
    a, b = (x.to(device) for x in _pair(64, 96))
    for residual, dtype in ((True, torch.float32), (False, torch.float16)):
        model = _net(residual).to(device).train()
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            out = model(a, b, return_coarse=True)
        assert all(f.dtype == dtype for f in out.coarse_flows), residual
        if residual:
            assert all(f.dtype == torch.float32 and torch.isfinite(f).all()
                       for f in (*out.flows, *out.coarse_flows))

    cfg = Config(**TINY, n_iters=3, residual_flow=True, seq_weight=1.0, device="cuda",
                 resolution=64, amp=True)
    model = _net().to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.amp.GradScaler("cuda")
    batch = (torch.rand(2, 3, 64, 64), torch.rand(2, 3, 64, 64),
             torch.randn(2, 2, 64, 64) * 4)
    loss, _ = train_step(model, batch, opt, scaler, cfg, device)
    assert torch.isfinite(torch.tensor(loss))
    assert all(torch.isfinite(p.grad).all() for p in model.parameters()
               if p.grad is not None)
    assert all(torch.isfinite(p).all() for p in model.parameters())
