"""``init_mode="global16"``: the starting flow from a global 1/16-scale match (v0.9)."""

import torch
import torch.nn.functional as F

from flowww.losses import init_loss, multiscale_loss
from flowww.model import GlobalInit, OpticalFlowNet
from flowww.ops import resize_flow


def shifted_features(dx, dy, h=12, w=16, c=32):
    """Distinct unit features; frame 2 is frame 1 moved by ``(dx, dy)`` cells."""
    big = F.normalize(torch.randn(1, c, h + 2 * abs(dy), w + 2 * abs(dx)), dim=1)
    y0, x0 = abs(dy), abs(dx)
    g1 = big[:, :, y0:y0 + h, x0:x0 + w]
    g2 = big[:, :, y0 - dy:y0 - dy + h, x0 - dx:x0 - dx + w]
    return g1, g2


def test_the_match_finds_a_large_translation_both_ways():
    # 9 cells at 1/16 scale is 144 px at full size, beyond any local lookup.
    dx, dy = 9, -3
    g1, g2 = shifted_features(dx, dy, h=14, w=24)
    fw, bw = GlobalInit.match(g1, g2, temperature=0.02, backward=True)
    # Pixels whose match stays inside frame 2.
    inner_fw = fw[0, :, 3:, : 24 - dx]
    assert torch.allclose(inner_fw[0], torch.full_like(inner_fw[0], dx), atol=0.05)
    assert torch.allclose(inner_fw[1], torch.full_like(inner_fw[1], dy), atol=0.05)
    inner_bw = bw[0, :, :14 - 3, dx:]
    assert torch.allclose(inner_bw[0], torch.full_like(inner_bw[0], -dx), atol=0.05)
    assert torch.allclose(inner_bw[1], torch.full_like(inner_bw[1], -dy), atol=0.05)


def test_no_backward_flow_unless_asked():
    g1, g2 = shifted_features(1, 1)
    assert GlobalInit.match(g1, g2, 0.1)[1] is None


def model(**kwargs):
    return OpticalFlowNet(base_ch=16, max_disp=2, corr_levels=2, residual_flow=True,
                          init_mode="global16", **kwargs)


def test_the_loop_starts_from_the_enlarged_match():
    m = model().eval()
    torch.nn.init.zeros_(m.flow_head_coarse.weight)
    torch.nn.init.zeros_(m.flow_head_coarse.bias)
    x, y = torch.rand(1, 3, 64, 96), torch.rand(1, 3, 64, 96)
    out = m(x, y, n_iters=2, return_coarse=True)
    assert out.init_flow.shape == (1, 2, 4, 6)
    start = resize_flow(out.init_flow, 16, 24)
    torch.testing.assert_close(out.coarse_flows[0], start)
    torch.testing.assert_close(out.coarse_flows[1], start)


def test_the_match_is_trained_only_by_its_own_loss_in_the_residual_design():
    m = model().train()
    x, y = torch.rand(2, 3, 64, 96), torch.rand(2, 3, 64, 96)
    gt = torch.randn(2, 2, 64, 96) * 5
    for weight, expect in ((0.0, False), (1.0, True)):
        m.zero_grad()
        out = m(x, y, return_coarse=True)
        loss, _ = multiscale_loss(out.flows, gt, x, y, coarse_flows=out.coarse_flows,
                                  seq_w=1.0, init_flow=out.init_flow, init_w=weight)
        loss.backward()
        grads = [p.grad for p in m.global_init.parameters()]
        has = any(g is not None and g.abs().sum() > 0 for g in grads)
        assert has is expect


def test_init_loss_is_zero_for_the_true_flow_at_its_scale():
    gt = torch.ones(1, 2, 64, 96) * 16
    assert init_loss(resize_flow(gt, 4, 6), gt).item() < 1e-6


def test_a_global_init_model_handles_odd_sizes():
    m = model().eval()
    x = torch.rand(1, 3, 116, 260)   # 29 x 65 at 1/4, odd at every scale below
    out = m(x, x)
    assert out.init_flow.shape == (1, 2, 8, 17)
    assert out.final.shape == (1, 2, 116, 260) and torch.isfinite(out.final).all()
