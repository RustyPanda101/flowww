"""``corr_mode="full_f1"``: the correlation pyramid with full-detail f1 (v0.9)."""

import pytest
import torch
import torch.nn.functional as F

from flowww.model import CostVolume, OpticalFlowNet


def smooth(b, c, h, w, cell=6, seed=0):
    """Features that vary slowly, so pooled and full-detail versions still match."""
    g = torch.Generator().manual_seed(seed)
    coarse = torch.randn(b, c, h // cell + 3, w // cell + 3, generator=g)
    return F.interpolate(coarse, size=(h + 3 * cell, w + 3 * cell), mode="bicubic",
                         align_corners=False)


def brute_force(f1, f2, r, levels):
    """The definition, one offset at a time, with grid_sample at exact coordinates."""
    f1, f2 = F.normalize(f1, dim=1), F.normalize(f2, dim=1)
    b, c, h, w = f1.shape
    step = 2 ** (levels - 1)
    f2p = F.pad(f2, [0, -w % step, 0, -h % step], mode="replicate")
    ys, xs = torch.meshgrid(torch.arange(h, dtype=torch.float32),
                            torch.arange(w, dtype=torch.float32), indexing="ij")
    out = []
    for lvl in range(levels):
        s = 2**lvl
        pooled = F.normalize(F.avg_pool2d(f2p, s, stride=s), dim=1)
        hl, wl = pooled.shape[-2:]
        for dy in range(-r, r + 1):
            for dx in range(-r, r + 1):
                px = (xs + 0.5) / s - 0.5 + dx          # level-l pixel coordinates
                py = (ys + 0.5) / s - 0.5 + dy
                grid = torch.stack([(2 * px + 1) / wl - 1, (2 * py + 1) / hl - 1], -1)
                sampled = F.grid_sample(pooled, grid.expand(b, h, w, 2), mode="bilinear",
                                        padding_mode="border", align_corners=False)
                value = (f1 * F.normalize(sampled, dim=1)).sum(1)
                inside = ((ys + s * dy >= 0) & (ys + s * dy < h)
                          & (xs + s * dx >= 0) & (xs + s * dx < w))
                out.append(value * inside)
    return torch.stack(out, 1)


@pytest.mark.parametrize("h, w, levels, r", [(16, 24, 3, 2), (13, 18, 3, 2),
                                             (11, 23, 4, 1), (9, 9, 1, 3)])
def test_full_f1_matches_the_definition(h, w, levels, r):
    f1, f2 = torch.randn(2, 5, h, w), torch.randn(2, 5, h, w)
    got = CostVolume(r, levels, mode="full_f1")(f1, f2)
    torch.testing.assert_close(got, brute_force(f1, f2, r, levels), atol=1e-5, rtol=0)


def test_level_zero_is_the_legacy_level_zero():
    f1, f2 = torch.randn(1, 4, 12, 20), torch.randn(1, 4, 12, 20)
    d = 25
    legacy = CostVolume(2, 3, mode="legacy")(f1, f2)[:, :d]
    full = CostVolume(2, 3, mode="full_f1")(f1, f2)[:, :d]
    assert torch.equal(legacy, full)


def test_every_value_is_a_cosine():
    f1, f2 = torch.randn(2, 8, 20, 28), torch.randn(2, 8, 20, 28)
    corr = CostVolume(3, 3, mode="full_f1")(f1, f2)
    assert corr.abs().max() <= 1 + 1e-5
    # Identical frames: the centre offset is exactly 1 at level 0.
    same = CostVolume(3, 3, mode="full_f1")(f1, f1)
    centre = (2 * 3 + 1) ** 2 // 2
    torch.testing.assert_close(same[:, centre], torch.ones_like(same[:, centre]))


def test_legacy_coarse_levels_are_not_cosines_but_full_f1_levels_are():
    """The fault the new mode fixes: pooled f2 was never re-normalised."""
    f = torch.randn(1, 16, 32, 32)
    d, centre = 25, 12
    legacy = CostVolume(2, 3, mode="legacy")(f, f)
    full = CostVolume(2, 3, mode="full_f1")(f, f)
    # Noise features pooled over 4x4 cells shrink well below unit length.
    assert legacy[:, 2 * d + centre].mean() < 0.8
    assert full[:, 2 * d + centre].mean() > legacy[:, 2 * d + centre].mean()


@pytest.mark.parametrize("lvl, k", [(1, 2), (2, 1), (2, -2)])
def test_a_shift_of_s_times_k_peaks_at_offset_k_on_level_l(lvl, k):
    s, r = 2**lvl, 3
    big = smooth(1, 6, 64, 64, cell=8)
    f1 = big[:, :, 12:44, 12:44]
    f2 = big[:, :, 12:44, 12 - s * k:44 - s * k]  # content moves right by s*k
    corr = CostVolume(r, 3, mode="full_f1")(f1, f2)
    d = 2 * r + 1
    level = corr[:, lvl * d * d:(lvl + 1) * d * d].reshape(1, d, d, 32, 32)
    inner = level[..., 8:24, 8:24].mean((-1, -2))[0]
    best = divmod(int(inner.argmax()), d)
    assert best == (r, r + k)


def test_self_correlation_peaks_at_zero_on_every_level():
    f = smooth(1, 6, 40, 40, cell=8)[:, :, :40, :40]
    corr = CostVolume(2, 3, mode="full_f1")(f, f)
    d = 5
    for lvl in range(3):
        level = corr[:, lvl * d * d:(lvl + 1) * d * d].mean((-1, -2))[0]
        assert int(level.argmax()) == d * d // 2


def test_full_f1_keeps_the_interface_and_marks_checkpoints():
    a = OpticalFlowNet(base_ch=16, max_disp=2, corr_levels=3, residual_flow=True)
    b = OpticalFlowNet(base_ch=16, max_disp=2, corr_levels=3, residual_flow=True,
                       corr_mode="full_f1")
    assert a.cost_vol.out_channels == b.cost_vol.out_channels
    assert sum(p.numel() for p in a.parameters()) == sum(p.numel() for p in b.parameters())
    with pytest.raises(RuntimeError):
        b.load_state_dict(a.state_dict())   # a legacy model's weights are refused
    with pytest.raises(RuntimeError):
        a.load_state_dict(b.state_dict())
    out = b.eval()(torch.rand(1, 3, 52, 76), torch.rand(1, 3, 52, 76))
    assert out.final.shape == (1, 2, 52, 76) and torch.isfinite(out.final).all()


def test_unknown_mode_is_refused():
    with pytest.raises(ValueError):
        CostVolume(2, 3, mode="bogus")
