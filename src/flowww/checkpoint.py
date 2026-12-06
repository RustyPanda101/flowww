"""Checkpoint saving and loading.

Checkpoints are always a dict, never a bare ``state_dict``::

    {"epoch", "model_state", "optim_state"?, "val_epe"?, "history"?, "config"}

``torch.compile`` wraps the module and stamps ``_orig_mod.`` into every key,
which made the baseline's checkpoints unloadable by an uncompiled model. Keys
are stripped on save so stored checkpoints are portable, and stripped again on
load so older checkpoints still work.
"""

from __future__ import annotations

import os
from typing import Any

import torch

_COMPILE_PREFIX = "_orig_mod."


def strip_compile_prefix(state: dict[str, Any]) -> dict[str, Any]:
    """Remove the ``_orig_mod.`` prefix ``torch.compile`` adds to every key."""
    return {k.replace(_COMPILE_PREFIX, ""): v for k, v in state.items()}


def save(path, model, *, epoch, config, optimizer=None, val_epe=None, history=None,
         extra=None):
    """Write a checkpoint with portable (uncompiled) parameter names."""
    payload = {
        "epoch": epoch,
        "model_state": strip_compile_prefix(model.state_dict()),
        "config": dict(config),
    }
    if optimizer is not None:
        payload["optim_state"] = optimizer.state_dict()
    if val_epe is not None:
        payload["val_epe"] = float(val_epe)
    if history is not None:
        payload["history"] = history
    payload.update(extra or {})
    # Write then rename, so a crash mid-save cannot destroy the previous file.
    tmp = f"{path}.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)
    return path


def load_into(path, model, *, optimizer=None, map_location="cpu", strict=True):
    """Load a checkpoint into ``model``, tolerating compiled or plain keys.

    Raises loudly on a mismatch. The baseline swallowed every failure with a
    bare ``except`` and silently restarted from scratch.
    """
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    state = strip_compile_prefix(ckpt.get("model_state", ckpt))
    target = getattr(model, "_orig_mod", model)  # unwrap a compiled module
    target.load_state_dict(state, strict=strict)

    if optimizer is not None:
        if "optim_state" not in ckpt:
            raise KeyError(
                f"{path} has no 'optim_state'; cannot resume the optimizer. "
                "Pass optimizer=None to load weights only."
            )
        optimizer.load_state_dict(ckpt["optim_state"])
    return ckpt
