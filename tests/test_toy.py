"""Synthetic layered pairs for local checks (flowww.toy)."""

import numpy as np
import torch

from flowww.ops import warp
from flowww.toy import ToyFlowDataset, render_pair, score


def _tensors(img1, img2, flow):
    t = lambda a: torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)[None].float()
    return t(img1) / 255, t(img2) / 255, t(flow)


def test_the_flow_aligns_every_visible_pixel():
    for seed in range(5):
        img1, img2, flow, occ = render_pair(np.random.default_rng(seed), (96, 128),
                                            max_motion=48)
        a, b, f = _tensors(img1, img2, flow)
        diff = (warp(b, f) - a).abs().mean(1)[0]
        still = (warp(b, f * 0) - a).abs().mean(1)[0]
        visible = ~torch.from_numpy(occ)
        assert diff[visible].mean() < 0.01 < still[visible].mean()


def test_pixels_that_leave_the_frame_are_occluded():
    img1, img2, flow, occ = render_pair(np.random.default_rng(0), (96, 128), max_motion=48)
    ys, xs = np.mgrid[0:96, 0:128]
    x2, y2 = np.rint(xs + flow[..., 0]), np.rint(ys + flow[..., 1])
    leaves = (x2 < 0) | (x2 >= 128) | (y2 < 0) | (y2 >= 96)
    assert leaves.any() and occ[leaves].all()


def test_motion_reaches_the_requested_range():
    largest = 0.0
    for seed in range(20):
        _, _, flow, _ = render_pair(np.random.default_rng(seed), (96, 128),
                                    max_motion=80, objects=(1, 1))
        largest = max(largest, float(np.linalg.norm(flow, axis=-1).max()))
    # Rotation and zoom about an object's centre add a little to its shift.
    assert 50 < largest <= 80 * 1.2


def test_thin_objects_are_bars_a_few_pixels_wide():
    from flowww.toy import _shape_mask

    for seed in range(10):
        mask, _ = _shape_mask(np.random.default_rng(seed), 96, 128, thin=True)
        # A bar 2-5 px wide: area / length, allowing for its rasterised ends.
        ys, xs = np.nonzero(mask)
        length = np.hypot(np.ptp(xs), np.ptp(ys)) + 1
        assert 1.5 <= mask.sum() / length <= 6


def test_pairs_are_deterministic_and_validation_differs_from_training():
    a = ToyFlowDataset(4, (64, 96), seed=0)
    b = ToyFlowDataset(4, (64, 96), seed=0)
    c = ToyFlowDataset(4, (64, 96), seed=1)
    assert torch.equal(a[2][2], b[2][2]) and not torch.equal(a[2][2], c[2][2])
    img1, img2, flow, occ, i = ToyFlowDataset(2, (64, 96), with_occlusion=True)[1]
    assert img1.shape == (3, 64, 96) and flow.shape == (2, 64, 96)
    assert occ.dtype == torch.bool and occ.shape == (64, 96) and i == 1


def test_score_reports_motion_and_occlusion_groups():
    from flowww.model import OpticalFlowNet

    model = OpticalFlowNet(base_ch=8, max_disp=2, corr_levels=2, n_iters=2).eval()
    r = score(model, n=4, size=(64, 96), max_motion=32, iterations=(1, 2),
              batch_size=2, workers=0)
    assert set(r["epe"]) == {"all", "matched", "unmatched", "s0-10", "s10-40", "s40+"}
    assert set(r["iter_sweep"]) == {"1", "2"}
    assert 0 < r["pixel_fraction"]["unmatched"] < 1


def test_train_run_trains_on_toy_pairs(tmp_path):
    from flowww.config import Config
    from flowww.train import run

    cfg = Config(name="toy", dataset="toy", subset_size=8, crop_size=(48, 64),
                 base_ch=8, max_disp=2, n_iters=2, batch_size=4, epochs=1,
                 num_workers=0, device="cpu", out_dir=str(tmp_path),
                 toy_max_motion=24)
    out = run(cfg)
    assert np.isfinite(out["best_val_epe"]) and (tmp_path / "toy" / "final.pt").exists()


def test_the_mix_mode_sets_the_share_of_fast_motion():
    import torch

    def fast_share(p):
        d = ToyFlowDataset(24, (128, 160), 3, 128.0, motion="mix", fast_prob=p)
        return float(torch.stack([d[i][2].norm(dim=0) for i in range(24)]).gt(40).float().mean())

    slow, fast = fast_share(0.0), fast_share(1.0)
    assert slow < 0.05 and fast > 0.4


def test_an_unknown_motion_mode_is_refused():
    import pytest

    with pytest.raises(ValueError, match="motion"):
        ToyFlowDataset(1, motion="fast")


def test_object_scale_grows_the_objects():
    import numpy as np
    from flowww.toy import _shape_mask

    small, _ = _shape_mask(np.random.default_rng(1), 256, 320, False, 1.0)
    large, _ = _shape_mask(np.random.default_rng(1), 256, 320, False, 1.5)
    assert 1.8 < large.sum() / small.sum() < 2.7
