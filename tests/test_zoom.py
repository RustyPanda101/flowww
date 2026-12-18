"""The ``zoom=2`` large-motion test on enlarged FlyingChairs pairs (v0.9)."""

import torch

from flowww import checkpoint as ckpt_io
from flowww.config import Config
from flowww.fullsize import score, zoom_batch
from flowww.iters import score_counts
from flowww.ops import warp
from flowww.train import build_model


def shifted(b=2, h=32, w=48, dx=3, dy=2):
    coarse = torch.rand(b, 3, h // 8, w // 8)
    img1 = torch.nn.functional.interpolate(coarse, (h, w), mode="bicubic",
                                           align_corners=False).clamp(0, 1)
    img2 = torch.roll(img1, (dy, dx), dims=(2, 3))
    gt = torch.zeros(b, 2, h, w)
    gt[:, 0], gt[:, 1] = dx, dy
    return img1, img2, gt


def test_zooming_doubles_the_size_and_the_motion():
    img1, img2, gt = shifted()
    z1, z2, zgt = zoom_batch(img1, img2, gt, 2)
    assert z1.shape == (2, 3, 64, 96) and zgt.shape == (2, 2, 64, 96)
    torch.testing.assert_close(zgt, torch.ones_like(zgt) * torch.tensor([6.0, 4.0]).view(1, 2, 1, 1))
    # The enlarged flow still aligns the enlarged frames, away from the wrapped edge.
    err = (warp(z2, zgt) - z1).abs()[..., 8:-8, 8:-8].mean()
    assert err < 0.02


def test_zoom_one_changes_nothing():
    batch = shifted()
    assert all(a is b for a, b in zip(zoom_batch(*batch, 1), batch))


def _checkpoint(tmp_path):
    cfg = Config(base_ch=8, max_disp=2, corr_levels=2, residual_flow=True, device="cpu",
                 n_iters=2)
    model = build_model(cfg, "cpu")
    for which in ("final", "best"):
        ckpt_io.save(str(tmp_path / f"{which}.pt"), model, epoch=1, config=cfg.to_dict(),
                     val_epe=1.0)
    return str(tmp_path / "final.pt")


def test_both_scorers_report_zoomed_pixels(tmp_path):
    path = _checkpoint(tmp_path)
    loader = [shifted()]
    r = score(path, loader, torch.device("cpu"), modes=("native",), zoom=2)
    assert r["zoom"] == 2 and list(r["modes"]) == ["native"]
    strata = r["modes"]["native"]["stratified"]
    assert sum(s["pixels"] for s in strata.values()) == 2 * 64 * 96
    assert strata["4-8"]["pixels"] == 2 * 64 * 96      # |(6, 4)| is about 7.2 px
    c = score_counts(path, loader, torch.device("cpu"), counts=(2, 3),
                     speed_batches=1, zoom=2)
    assert c["zoom"] == 2 and c["input_hw"] == [64, 96]
