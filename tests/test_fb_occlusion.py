"""``fb_occlusion``: the forward-backward check fed to the GRU (v0.9)."""

import torch

from flowww.model import FB_CHANNELS, OpticalFlowNet, fb_consistency
from flowww.sintel import flows_by_iteration


def const(u, v, h=12, w=16):
    f = torch.zeros(1, 2, h, w)
    f[:, 0], f[:, 1] = u, v
    return f


def test_consistent_flows_pass_the_check():
    check = fb_consistency(const(3, 1), const(-3, -1))
    assert check.shape == (1, FB_CHANNELS, 12, 16)
    assert check[:, 0].abs().max() < 1e-6
    assert torch.equal(check[:, 2], torch.ones_like(check[:, 2]))


def test_pixels_that_leave_the_frame_are_marked():
    check = fb_consistency(const(3, 0), const(-3, 0))
    leaves = check[0, 1]
    assert leaves[:, -3:].min() == 1 and leaves[:, :-3].max() == 0


def test_a_hidden_region_fails_the_check():
    """Background moves 4 px right; a still object covers where some of it lands."""
    fw = const(4, 0, w=24)
    bw = const(-4, 0, w=24)
    bw[:, :, :, 10:16] = 0       # frame 2's object does not move back
    check = fb_consistency(fw, bw)[0, 0]
    # Pixels landing on the object (x + 4 in 10..15) are hidden in frame 2.
    assert check[:, 6:12].min() > 1.0
    assert check[:, :5].max() < 1e-6


def model(**kwargs):
    torch.manual_seed(0)
    return OpticalFlowNet(base_ch=16, max_disp=2, corr_levels=2, residual_flow=True,
                          norm="instance", loop_norm="none", decoder_norm="instance",
                          joint_encoder=True, fb_occlusion=True, **kwargs)


def test_the_gru_gets_three_more_channels_through_a_small_conv():
    m = model()
    plain = OpticalFlowNet(base_ch=16, max_disp=2, corr_levels=2)
    assert m.gru.update.in_channels == plain.gru.update.in_channels + 16 // 4
    assert m.occ_enc[0].in_channels == FB_CHANNELS


def test_skipping_the_backward_pass_equals_a_fully_dropped_check():
    m = model(fb_dropout=1.0).train()
    x, y = torch.rand(2, 3, 48, 64), torch.rand(2, 3, 48, 64)
    dropped = m(x, y).final
    skipped = m(x, y, fb_check=False).final
    torch.testing.assert_close(dropped, skipped)


def test_the_check_changes_the_prediction():
    m = model().eval()
    x, y = torch.rand(1, 3, 48, 64), torch.rand(1, 3, 48, 64)
    assert not torch.allclose(m(x, y).final, m(x, y, fb_check=False).final)


def test_the_backward_pass_carries_no_gradients():
    m = model().train()
    x, y = torch.rand(2, 3, 48, 64), torch.rand(2, 3, 48, 64)
    calls = []
    original = m._step

    def spy(ref, other, flow, h, check):
        calls.append(torch.is_grad_enabled())
        return original(ref, other, flow, h, check)

    m._step = spy
    m(x, y, n_iters=3).final.sum().backward()
    assert calls == [False, True] * 3       # backward first, then forward, each step


def test_one_pass_decodes_every_count_with_the_check_and_a_global_start():
    m = model(init_mode="global16").eval()
    x, y = torch.rand(1, 3, 64, 96), torch.rand(1, 3, 64, 96)
    with torch.no_grad():
        flows, _ = flows_by_iteration(m, x, y, (1, 3, 5))
        for k in (1, 3, 5):
            torch.testing.assert_close(flows[k], m(x, y, n_iters=k).final)
