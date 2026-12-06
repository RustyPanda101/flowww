"""Checkpoint portability.

The baseline saved from a torch.compile-wrapped model, stamping ``_orig_mod.``
into every key, so checkpoints could not be loaded by a plain module.
"""

import pytest
import torch

from flowww.checkpoint import load_into, save, strip_compile_prefix
from flowww.model import OpticalFlowNet


def _net():
    return OpticalFlowNet(base_ch=32, max_disp=4, n_iters=1)


def test_strip_prefix():
    assert strip_compile_prefix({"_orig_mod.encoder.w": 1, "decoder.b": 2}) == {
        "encoder.w": 1, "decoder.b": 2
    }


def test_roundtrip_restores_weights(tmp_path):
    a, b = _net(), _net()
    p = save(tmp_path / "c.pt", a, epoch=3, config={"base_ch": 32}, val_epe=1.23)
    load_into(p, b)
    for (_, x), (_, y) in zip(a.state_dict().items(), b.state_dict().items()):
        assert torch.equal(x, y)


def test_saved_keys_have_no_compile_prefix(tmp_path):
    p = save(tmp_path / "c.pt", _net(), epoch=1, config={})
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    assert not any(k.startswith("_orig_mod.") for k in ckpt["model_state"])


def test_legacy_compiled_checkpoint_still_loads(tmp_path):
    """REGRESSION: models/*.pt on disk all carry the _orig_mod. prefix."""
    net = _net()
    legacy = {"_orig_mod." + k: v for k, v in net.state_dict().items()}
    p = tmp_path / "legacy.pt"
    torch.save({"epoch": 60, "model_state": legacy, "config": {}}, p)
    load_into(p, _net(), strict=True)      # must not raise


def test_metadata_is_preserved(tmp_path):
    p = save(tmp_path / "c.pt", _net(), epoch=7,
             config={"base_ch": 32, "max_disp": 4}, val_epe=0.5,
             history={"epe": [1.0, 0.5]})
    ckpt = torch.load(p, map_location="cpu", weights_only=False)
    assert ckpt["epoch"] == 7
    assert ckpt["val_epe"] == 0.5
    assert ckpt["config"]["base_ch"] == 32
    assert ckpt["history"]["epe"] == [1.0, 0.5]


def test_optimizer_state_roundtrip(tmp_path):
    net = _net()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3)
    net(torch.randn(1, 3, 32, 32), torch.randn(1, 3, 32, 32)).final.mean().backward()
    opt.step()
    p = save(tmp_path / "c.pt", net, epoch=1, config={}, optimizer=opt)

    net2 = _net()
    opt2 = torch.optim.AdamW(net2.parameters(), lr=1e-3)
    load_into(p, net2, optimizer=opt2)
    assert opt2.state_dict()["state"], "optimizer state must actually be restored"


def test_resuming_without_optim_state_fails_loudly(tmp_path):
    """The baseline swallowed this and silently restarted from scratch."""
    p = save(tmp_path / "c.pt", _net(), epoch=1, config={})
    net = _net()
    with pytest.raises(KeyError, match="optim_state"):
        load_into(p, net, optimizer=torch.optim.AdamW(net.parameters()))


def test_architecture_mismatch_fails_loudly(tmp_path):
    p = save(tmp_path / "c.pt", OpticalFlowNet(base_ch=32, max_disp=4, n_iters=1),
             epoch=1, config={})
    with pytest.raises(RuntimeError):
        load_into(p, OpticalFlowNet(base_ch=64, max_disp=4, n_iters=1), strict=True)
