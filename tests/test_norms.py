"""Normalisation by component and the joint encoder call (v0.9)."""

import pytest
import torch
import torch.nn as nn

from flowww.config import Config, preset
from flowww.model import OpticalFlowNet, _norm_layer


def norm_types(module):
    return {type(m) for m in module.modules()
            if isinstance(m, (nn.BatchNorm2d, nn.InstanceNorm2d, nn.GroupNorm))}


def test_none_is_an_identity_and_its_convs_get_a_bias():
    assert isinstance(_norm_layer("none", 8), nn.Identity)
    model = OpticalFlowNet(base_ch=16, max_disp=2, loop_norm="none")
    convs = [m for m in model.cv_enc.modules() if isinstance(m, nn.Conv2d)]
    assert convs and all(c.bias is not None for c in convs)
    assert not norm_types(model.cv_enc)


def test_each_component_gets_its_own_norm():
    model = OpticalFlowNet(base_ch=16, max_disp=2, norm="instance", loop_norm="none",
                           decoder_norm="batch")
    assert norm_types(model.encoder) == {nn.InstanceNorm2d}
    assert norm_types(model.cv_enc) == set()
    assert norm_types(model.decoder) == {nn.BatchNorm2d}


def test_loop_and_decoder_follow_norm_unless_given():
    model = OpticalFlowNet(base_ch=16, max_disp=2, norm="group")
    for part in (model.encoder, model.cv_enc, model.decoder):
        assert norm_types(part) == {nn.GroupNorm}
    arch = Config(norm="instance").architecture()
    assert arch["loop_norm"] == arch["decoder_norm"] == "instance"


def _pair(**kwargs):
    torch.manual_seed(0)
    a = OpticalFlowNet(base_ch=16, max_disp=2, corr_levels=2, **kwargs)
    b = OpticalFlowNet(base_ch=16, max_disp=2, corr_levels=2, joint_encoder=True, **kwargs)
    b.load_state_dict(a.state_dict())
    return a, b


def test_joint_and_separate_calls_agree_in_eval_mode():
    a, b = _pair()
    a.eval(), b.eval()
    x, y = torch.rand(2, 3, 48, 64), torch.rand(2, 3, 48, 64)
    torch.testing.assert_close(a(x, y).final, b(x, y).final, atol=1e-5, rtol=1e-5)


def test_the_joint_call_shares_batchnorm_statistics_in_training():
    """Separate calls normalise each frame by its own batch: the frames drift."""
    a, b = _pair()
    a.train(), b.train()
    x = torch.rand(2, 3, 48, 64)
    y = x * 0.5 + 0.4             # same content, different statistics
    fa1, fa2, _, _ = a._encode(x, y)
    fb1, fb2, _, _ = b._encode(x, y)
    assert not torch.allclose(fa1, fb1, atol=1e-4)
    # With shared statistics, img1's features no longer depend on img2 alone.
    assert torch.isfinite(fb1).all() and fb1.shape == fa1.shape


def test_instance_norm_needs_no_joint_call():
    a, b = _pair(norm="instance", loop_norm="none", decoder_norm="instance")
    a.train(), b.train()
    x, y = torch.rand(2, 3, 48, 64), torch.rand(2, 3, 48, 64)
    torch.testing.assert_close(a._encode(x, y)[0], b._encode(x, y)[0], atol=1e-5, rtol=1e-5)


def test_instance_norm_features_do_not_depend_on_the_rest_of_the_batch():
    model = OpticalFlowNet(base_ch=16, max_disp=2, norm="instance").train()
    x = torch.rand(3, 3, 48, 64)
    alone = model.encoder(x[:1])[0]
    together = model.encoder(x)[0][:1]
    torch.testing.assert_close(alone, together, atol=1e-5, rtol=1e-5)


def test_p1_uses_instance_norm_in_the_encoder_and_none_in_the_loop():
    from flowww.train import build_model
    model = build_model(preset("p1_pyramid_norm", base_ch=16), "cpu")
    assert norm_types(model.encoder) == {nn.InstanceNorm2d}
    assert norm_types(model.cv_enc) == set()
    assert norm_types(model.decoder) == {nn.BatchNorm2d}
    assert model.joint_encoder and model.cost_vol.mode == "full_f1"


def test_an_unknown_norm_is_refused():
    with pytest.raises(ValueError):
        _norm_layer("layer", 8)
