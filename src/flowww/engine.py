"""Device handling and the train/validate steps.

Kept free of dataset and CLI concerns so the loop can be exercised on synthetic
tensors without FlyingChairs present -- which is how it is tested, since
training runs on a remote server rather than the development machine.
"""

from __future__ import annotations

import random

import numpy as np
import torch

from .losses import multiscale_loss
from .metrics import EPEAccumulator
from .ops import normalize_imgs


def resolve_device(spec: str = "auto") -> torch.device:
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(spec)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def amp_enabled(device: torch.device, requested: bool) -> bool:
    """Mixed precision only applies on CUDA.

    The baseline hard-coded ``autocast("cuda")`` unconditionally, which made the
    training path CUDA-only even when the device resolved to CPU.
    """
    return bool(requested) and device.type == "cuda"


def model_inputs(img1, img2, cfg):
    """ImageNet-normalise both frames, in the configured memory format."""
    fmt = torch.channels_last if cfg.channels_last else torch.contiguous_format
    return (normalize_imgs(img1).contiguous(memory_format=fmt),
            normalize_imgs(img2).contiguous(memory_format=fmt))


def train_step(model, batch, optimizer, scaler, cfg, device, sync: bool = True):
    """One optimisation step.

    Returns ``(loss, epe_full)`` as floats. With ``sync=False`` it returns
    detached tensors ``(loss, epe_full, grad_norm)`` instead, so the training
    loop does not stall the GPU on every step just to log a number.
    """
    img1, img2, flow_gt = (t.to(device, non_blocking=True) for t in batch)
    use_amp = amp_enabled(device, cfg.amp)
    grad_norm = torch.zeros((), device=device)

    optimizer.zero_grad(set_to_none=True)
    with torch.autocast(device_type=device.type, enabled=use_amp):
        out = model(*model_inputs(img1, img2, cfg),
                    return_coarse=cfg.seq_weight > 0)
        loss, epe_full = multiscale_loss(
            out.flows, flow_gt, img1, img2,
            weights=cfg.scale_weights,
            smooth_w=cfg.smooth_weight,
            grad_w=cfg.grad_weight,
            photo_w=cfg.photo_weight,
            coarse_flows=out.coarse_flows,
            seq_w=cfg.seq_weight,
            seq_gamma=cfg.seq_gamma,
            sync=sync,
            init_flow=out.init_flow,
            init_w=cfg.init_weight,
        )

    scaler.scale(loss).backward()
    if cfg.grad_clip:
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
    scaler.step(optimizer)
    scaler.update()
    if not sync:
        return loss.detach(), epe_full, grad_norm.detach()
    return loss.item(), epe_full


@torch.no_grad()
def explain_nonfinite(model, batch, cfg, device) -> str:
    """Say where NaN/inf first appears, for a machine nobody can log in to.

    Comparing mixed with full precision separates the causes: bad only with AMP
    means an fp16 overflow (large inputs) or a faulty GPU/cuDNN kernel (small
    inputs); bad in both means bad weights, data or model code.
    """
    named = [*model.named_parameters(), *model.named_buffers()]
    broken = [n for n, t in named if not torch.isfinite(t).all()]
    images = [t.to(device) for t in batch]
    lines = [f"inputs finite (img1, img2, flow): "
             f"{[bool(torch.isfinite(t).all()) for t in images]}",
             f"non-finite weights/buffers: {len(broken)} {broken[:5]}"]

    for label, amp in (("mixed precision", amp_enabled(device, cfg.amp)),
                       ("full precision", False)):
        first: list[str] = []

        def hook(name):
            def check(module, inputs, output):
                if first or not torch.is_tensor(output) or torch.isfinite(output).all():
                    return
                x = inputs[0]
                first.append(
                    f"{name} ({type(module).__name__}): input {x.dtype} finite="
                    f"{bool(torch.isfinite(x).all())} absmax={x.abs().max().item():.3g}"
                    f" -> output {output.dtype} nan={int(output.isnan().sum())}"
                    f" inf={int(output.isinf().sum())} of {output.numel()}")
            return check

        handles = [m.register_forward_hook(hook(n)) for n, m in model.named_modules()
                   if n and not any(m.children())]
        try:
            with torch.autocast(device_type=device.type, enabled=amp):
                out = model(*model_inputs(images[0], images[1], cfg))
            ok = bool(torch.isfinite(out.final).all())
            lines.append(f"{label} (amp={amp}): output finite={ok}, "
                         f"first bad layer: {first[0] if first else 'none'}")
        except RuntimeError as exc:
            lines.append(f"{label}: check failed: {str(exc)[:200]}")
        finally:
            for h in handles:
                h.remove()
    return "\n".join(lines)


@torch.no_grad()
def validate(model, loader, cfg, device, n_iters: int | None = None):
    """Evaluate, returning ``(mean_loss, EPEAccumulator)``.

    EPE is accumulated per pixel rather than per batch, so a short final batch
    cannot skew the mean.
    """
    model.eval()
    acc = EPEAccumulator()
    losses = []
    use_amp = amp_enabled(device, cfg.amp)

    for batch in loader:
        img1, img2, flow_gt = (t.to(device, non_blocking=True) for t in batch)
        with torch.autocast(device_type=device.type, enabled=use_amp):
            out = model(*model_inputs(img1, img2, cfg), n_iters=n_iters)
            loss, _ = multiscale_loss(
                out.flows, flow_gt, img1, img2,
                weights=cfg.scale_weights,
                smooth_w=cfg.smooth_weight,
                grad_w=cfg.grad_weight,
                photo_w=cfg.photo_weight,
            )
        losses.append(loss.item())
        acc.update(out.final.float(), flow_gt)

    model.train()
    return (sum(losses) / max(len(losses), 1)), acc
