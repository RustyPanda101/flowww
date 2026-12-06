"""End-to-end training-loop checks on synthetic data.

The dataset lives on a remote server, so the loop is validated here against
random tensors: this catches device handling, AMP wiring, scheduler stepping and
checkpoint round-trips without FlyingChairs being present.
"""

import torch
from torch.utils.data import DataLoader, Dataset

from flowww.config import Config, preset
from flowww.engine import amp_enabled, resolve_device, set_seed, train_step, validate
from flowww.metrics import EPEAccumulator
from flowww.model import OpticalFlowNet


class SyntheticFlow(Dataset):
    """Random image pairs with a constant-flow label. Shapes only, not learnable."""

    def __init__(self, n=4, size=64):
        self.n, self.size = n, size

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        g = torch.Generator().manual_seed(i)
        img1 = torch.rand(3, self.size, self.size, generator=g)
        img2 = torch.rand(3, self.size, self.size, generator=g)
        flow = torch.full((2, self.size, self.size), 2.0)
        return img1, img2, flow


def _cfg(**kw):
    base = dict(base_ch=16, max_disp=2, n_iters=2, resolution=64,
                batch_size=2, amp=False, device="cpu")
    base.update(kw)
    return Config(**base)


def _model(cfg):
    return OpticalFlowNet(base_ch=cfg.base_ch, max_disp=cfg.max_disp,
                          n_iters=cfg.n_iters, corr_levels=cfg.corr_levels,
                          norm=cfg.norm)


def test_amp_is_disabled_on_cpu():
    """REGRESSION: the baseline hard-coded autocast('cuda')."""
    assert amp_enabled(torch.device("cpu"), True) is False
    assert amp_enabled(torch.device("cpu"), False) is False


def test_resolve_device_respects_explicit_choice():
    assert resolve_device("cpu").type == "cpu"
    assert resolve_device("auto").type in {"cpu", "cuda"}


def test_train_step_runs_and_updates_weights():
    cfg = _cfg()
    device = torch.device("cpu")
    model = _model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler(device.type, enabled=False)
    before = model.decoder.head_full.weight.detach().clone()

    batch = next(iter(DataLoader(SyntheticFlow(), batch_size=2)))
    loss, epe = train_step(model, batch, opt, scaler, cfg, device)

    assert torch.isfinite(torch.tensor(loss)) and epe > 0
    assert not torch.equal(before, model.decoder.head_full.weight)


def test_train_step_with_sequence_loss_trains_the_recurrence():
    """E2 wiring: seq_weight>0 must produce gradient at flow_head_coarse."""
    cfg = _cfg(seq_weight=0.5)
    device = torch.device("cpu")
    model = _model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler(device.type, enabled=False)
    batch = next(iter(DataLoader(SyntheticFlow(), batch_size=2)))
    train_step(model, batch, opt, scaler, cfg, device)
    assert model.flow_head_coarse.weight.grad.abs().sum() > 0


def test_loss_decreases_when_overfitting_one_batch():
    """The strongest end-to-end signal available without the dataset."""
    cfg = _cfg()
    device = torch.device("cpu")
    model = _model(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    scaler = torch.amp.GradScaler(device.type, enabled=False)
    batch = next(iter(DataLoader(SyntheticFlow(n=2), batch_size=2)))

    first, _ = train_step(model, batch, opt, scaler, cfg, device)
    for _ in range(25):
        last, _ = train_step(model, batch, opt, scaler, cfg, device)
    assert last < first, f"loss did not decrease: {first:.4f} -> {last:.4f}"


def test_validate_returns_metrics():
    cfg = _cfg()
    device = torch.device("cpu")
    model = _model(cfg).to(device)
    loader = DataLoader(SyntheticFlow(n=4), batch_size=2)
    loss, acc = validate(model, loader, cfg, device)
    assert torch.isfinite(torch.tensor(loss))
    assert acc.count == 4 * 64 * 64
    assert "EPE" in acc.report()


def test_validate_restores_training_mode():
    cfg = _cfg()
    model = _model(cfg)
    model.train()
    validate(model, DataLoader(SyntheticFlow(n=2), batch_size=2), cfg,
             torch.device("cpu"))
    assert model.training, "validate() must leave the model in train mode"


def test_validate_honours_iteration_override():
    """E3 sweeps inference iterations without retraining."""
    cfg = _cfg()
    model = _model(cfg)
    loader = DataLoader(SyntheticFlow(n=2), batch_size=2)
    a = validate(model, loader, cfg, torch.device("cpu"), n_iters=1)[1].epe
    b = validate(model, loader, cfg, torch.device("cpu"), n_iters=5)[1].epe
    assert a != b, "iteration count must actually change the prediction"


def test_set_seed_makes_model_init_reproducible():
    set_seed(7)
    a = OpticalFlowNet(base_ch=16, max_disp=2, n_iters=1).decoder.head_full.weight.clone()
    set_seed(7)
    b = OpticalFlowNet(base_ch=16, max_disp=2, n_iters=1).decoder.head_full.weight
    assert torch.equal(a, b)


def test_presets_build_valid_configs():
    for name in ("e2_seqloss", "e5_corr_pyramid", "e6_instancenorm", "e7_raft_aug"):
        cfg = preset(name)
        assert cfg.name == name
        OpticalFlowNet(base_ch=16, max_disp=2, n_iters=1,
                       corr_levels=cfg.corr_levels, norm=cfg.norm)


def test_config_roundtrip(tmp_path):
    cfg = preset("e5_corr_pyramid", lr=1e-4)
    p = tmp_path / "c.json"
    cfg.save(p)
    assert Config.load(p).corr_levels == 3 and Config.load(p).lr == 1e-4


def test_epe_accumulator_is_pixel_weighted():
    """Uneven batch sizes must not skew the mean (the baseline averaged batches)."""
    acc = EPEAccumulator()
    gt = torch.zeros(1, 2, 4, 4)
    big = torch.zeros(3, 2, 4, 4)
    big[:, 0] = 10.0
    acc.update(torch.zeros(1, 2, 4, 4), gt)          # 16 px, error 0
    acc.update(big, torch.zeros(3, 2, 4, 4))         # 48 px, error 10
    assert abs(acc.epe - 7.5) < 1e-3                 # (0*16 + 10*48) / 64


def test_viz_writes_expected_files(tmp_path):
    from flowww.viz import flow_diagnostics, magnitude_histogram

    img = torch.rand(3, 32, 32)
    pred, gt = torch.randn(2, 32, 32), torch.randn(2, 32, 32)
    epe = flow_diagnostics(img, pred, gt, tag="t1", out_dir=str(tmp_path / "d"))
    magnitude_histogram(pred, gt, tag="t1", out_dir=str(tmp_path / "h"))
    assert (tmp_path / "d" / "diagnostic_t1.png").exists()
    assert (tmp_path / "h" / "hist_t1.png").exists()
    assert epe > 0


def test_inference_reconstruction_uses_the_training_convention():
    """REGRESSION: the old notebook warped frame1; the loss warps frame2."""
    from flowww.inference import reconstruction_error

    dx, dy = 4, -2
    f1 = torch.rand(1, 3, 48, 48)
    f2 = torch.roll(f1, shifts=(dy, dx), dims=(2, 3))
    flow = torch.zeros(1, 2, 48, 48)
    flow[:, 0], flow[:, 1] = dx, dy

    _, err_true = reconstruction_error(f1, f2, flow)
    _, err_zero = reconstruction_error(f1, f2, torch.zeros_like(flow))
    interior = slice(8, -8)
    assert err_true[:, interior, interior].mean() < err_zero[:, interior, interior].mean()


def test_predict_flow_shape_and_iteration_override():
    from flowww.inference import predict_flow

    model = OpticalFlowNet(base_ch=16, max_disp=2, n_iters=2).eval()
    a = predict_flow(model, torch.rand(1, 3, 64, 64), torch.rand(1, 3, 64, 64))
    assert a.shape == (1, 2, 64, 64)
    b = predict_flow(model, torch.rand(1, 3, 64, 64), torch.rand(1, 3, 64, 64), n_iters=5)
    assert b.shape == (1, 2, 64, 64)
