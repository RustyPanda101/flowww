"""Model shape, capacity and architecture invariants."""

import pytest
import torch

from flowww.model import CostVolume, FlowOutput, OpticalFlowNet

BASELINE_PARAMS = 4_245_064


def _net(**kw):
    kw.setdefault("base_ch", 96)
    kw.setdefault("max_disp", 4)
    kw.setdefault("n_iters", 2)
    return OpticalFlowNet(**kw)


def test_baseline_parameter_count_is_unchanged():
    """Pins the trained baseline's capacity: 4,245,064 at base_ch=96, max_disp=4."""
    net = OpticalFlowNet(base_ch=96, max_disp=4, n_iters=6)
    n = sum(p.numel() for p in net.parameters() if p.requires_grad)
    assert n == BASELINE_PARAMS


def test_output_scales_are_quarter_half_full():
    out = _net()(torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64))
    assert [tuple(f.shape) for f in out.flows] == [
        (2, 2, 16, 16), (2, 2, 32, 32), (2, 2, 64, 64)
    ]


def test_output_is_tuple_compatible():
    """FlowOutput must stay unpackable — the notebooks rely on it."""
    out = _net()(torch.randn(1, 3, 64, 64), torch.randn(1, 3, 64, 64))
    s2, s1, full = out
    assert isinstance(out, FlowOutput)
    assert torch.equal(full, out.final) and torch.equal(s2, out[0])


def test_coarse_flows_are_opt_in():
    net = _net(n_iters=4)
    a = net(torch.randn(1, 3, 64, 64), torch.randn(1, 3, 64, 64))
    b = net(torch.randn(1, 3, 64, 64), torch.randn(1, 3, 64, 64), return_coarse=True)
    assert a.coarse_flows == []
    assert len(b.coarse_flows) == 4
    assert all(f.shape == (1, 2, 16, 16) for f in b.coarse_flows)


def test_iteration_count_can_be_overridden_at_inference():
    """Needed for the E3 iteration sweep without retraining."""
    net = _net(n_iters=2)
    out = net(torch.randn(1, 3, 64, 64), torch.randn(1, 3, 64, 64),
              n_iters=7, return_coarse=True)
    assert len(out.coarse_flows) == 7


def test_odd_base_ch_is_rejected():
    """base_ch must be even: the GRU input width uses base_ch // 2."""
    with pytest.raises(ValueError, match="even"):
        OpticalFlowNet(base_ch=97)


def test_gradients_reach_every_parameter():
    """All three scales must be supervised for the whole network to train.

    flow_head_coarse has no direct path to any output -- it influences the
    result only through the recurrence -- so this also pins that the indirect
    path works.
    """
    net = _net()
    out = net(torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64))
    sum(f.abs().mean() for f in out.flows).backward()
    missing = [n for n, p in net.named_parameters()
               if p.requires_grad and p.grad is None]
    assert missing == [], f"no gradient reached: {missing}"
    assert net.flow_head_coarse.weight.grad.abs().sum() > 0


def test_intermediate_heads_are_trained_only_by_multiscale_supervision():
    """The s2/s1 heads are dead ends w.r.t. flow_full.

    Documents why SCALE_WEIGHTS matters structurally: dropping the coarse terms
    from the loss would leave head_s2 and head_s1 untrained entirely.
    """
    net = _net()
    out = net(torch.randn(1, 3, 64, 64), torch.randn(1, 3, 64, 64))
    out.final.abs().mean().backward()
    assert net.decoder.head_s2.weight.grad is None
    assert net.decoder.head_s1.weight.grad is None
    assert net.decoder.head_full.weight.grad is not None


def test_forward_is_finite():
    out = _net()(torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64))
    assert all(torch.isfinite(f).all() for f in out.flows)


def test_non_square_input_is_supported():
    out = _net()(torch.randn(1, 3, 64, 96), torch.randn(1, 3, 64, 96))
    assert tuple(out.final.shape) == (1, 2, 64, 96)


@pytest.mark.parametrize("norm", ["batch", "instance", "group"])
def test_norm_variants_build_and_run(norm):
    """E6 swaps the encoder normalisation; all variants must stay runnable."""
    out = _net(norm=norm)(torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64))
    assert torch.isfinite(out.final).all()


def test_cost_volume_channel_count():
    assert CostVolume(max_disp=4, levels=1).out_channels == 81
    assert CostVolume(max_disp=4, levels=3).out_channels == 243


def test_cost_volume_pyramid_preserves_spatial_shape():
    """E5: extra levels widen the channel axis, never the spatial one."""
    f1, f2 = torch.randn(2, 16, 32, 32), torch.randn(2, 16, 32, 32)
    out = CostVolume(max_disp=4, levels=3)(f1, f2)
    assert tuple(out.shape) == (2, 243, 32, 32)


def test_cost_volume_self_correlation_peaks_at_zero_displacement():
    """Identical inputs: the centre offset must be the maximum correlation."""
    f = torch.randn(1, 32, 16, 16)
    corr = CostVolume(max_disp=4, levels=1)(f, f)
    centre = (2 * 4 + 1) ** 2 // 2
    interior = corr[..., 6:-6, 6:-6]
    assert (interior.argmax(dim=1) == centre).all()


def test_corr_levels_changes_capacity_but_not_interface():
    a = OpticalFlowNet(base_ch=32, max_disp=4, n_iters=1, corr_levels=1)
    b = OpticalFlowNet(base_ch=32, max_disp=4, n_iters=1, corr_levels=3)
    assert sum(p.numel() for p in b.parameters()) > sum(p.numel() for p in a.parameters())
    x = torch.randn(1, 3, 64, 64)
    assert b(x, x).final.shape == a(x, x).final.shape


@pytest.mark.parametrize("norm,expect_drift", [("batch", True), ("instance", False)])
def test_separate_encoder_calls_shift_features_only_under_batchnorm(norm, expect_drift):
    """Pins the mechanism experiment E6 targets.

    The encoder is applied to each frame in its own call, so in ``train()`` mode
    BatchNorm normalises ``f1`` and ``f2`` by *different* batch statistics before
    they are correlated. Encoding the concatenated batch instead shares one set
    of statistics, so the gap between the two is the size of the effect.

    InstanceNorm is per-sample by construction and must show no gap at all --
    that is the whole reason E6 proposes it.
    """
    net = _net(norm=norm).train()
    a = torch.randn(4, 3, 64, 64)
    b = torch.randn(4, 3, 64, 64) * 1.5 + 0.3   # deliberately different statistics

    with torch.no_grad():
        f2_separate, _, _ = net.encoder(b)
        joint, _, _ = net.encoder(torch.cat([a, b], dim=0))
    drift = ((f2_separate - joint[4:]).norm() / joint[4:].norm()).item()

    if expect_drift:
        assert drift > 0.01
    else:
        assert drift == pytest.approx(0.0, abs=1e-6)


def test_cost_volume_channel_order_is_row_major_dy_then_dx():
    """Pins the displacement-to-channel mapping the cost volume commits to.

    ``cv_enc``'s learned weights are tied to this ordering, so any future
    reimplementation of the 81-offset loop -- a vectorised one, say -- must
    reproduce it exactly or every existing checkpoint silently decodes a
    permuted cost volume. Nothing else in the suite would catch that.
    """
    import torch.nn.functional as F

    max_disp, k = 4, 9
    f1 = F.normalize(torch.randn(2, 16, 12, 12), p=2, dim=1)
    f2 = F.normalize(torch.randn(2, 16, 12, 12), p=2, dim=1)
    corr = CostVolume(max_disp=max_disp, levels=1)(f1, f2)

    assert corr.shape[1] == k * k
    h, w = f1.shape[-2:]
    padded = F.pad(f2, [max_disp] * 4)
    for dy, dx in [(0, 0), (-4, 4), (3, -2), (4, 4), (-1, 0)]:
        window = padded[
            :, :, max_disp + dy : max_disp + dy + h, max_disp + dx : max_disp + dx + w
        ]
        expected = (f1 * window).sum(dim=1)
        channel = (dy + max_disp) * k + (dx + max_disp)
        assert torch.allclose(corr[:, channel], expected, atol=1e-6)
