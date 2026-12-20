"""Pick the batch size and memory layout by timing real training steps.

A full GPU is not the same as a fast one: past a point, bigger batches use more
memory without processing more images per second, while giving the optimiser
fewer updates. So this picks the *smallest* batch that is close to the fastest.
"""

from __future__ import annotations

import gc
import json
import math
import os
import time
from dataclasses import replace

import torch

from .config import Config
from .data import CHAIRS_SIZE
from .engine import amp_enabled, explain_nonfinite, resolve_device, train_step
from .runtime import available_cpus, shm_free_bytes
from .train import build_model

BASE_BATCH = 32        # the batch size that the default learning rate belongs to
NEAR_BEST = 0.95       # accept this fraction of the top speed
MAX_MEMORY = 0.85      # leave room for validation and fragmentation


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _timed_steps(cfg, device, warmup: int, steps: int) -> dict:
    model = build_model(cfg, device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5,
                                  fused=device.type == "cuda")
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled(device, cfg.amp))
    shape = (cfg.batch_size, 3, *cfg.train_size)
    batch = (torch.rand(shape, device=device), torch.rand(shape, device=device),
             torch.randn(cfg.batch_size, 2, *shape[2:], device=device) * 5)
    start, bad = 0.0, torch.zeros((), device=device)
    for i in range(warmup + steps):
        if i == warmup:
            _sync(device)
            start = time.perf_counter()
        loss, _, _ = train_step(model, batch, optimizer, scaler, cfg, device,
                                sync=False)
        bad += ~torch.isfinite(loss)
    _sync(device)
    seconds = time.perf_counter() - start
    if bad.item():
        # Better to stop here, in the first minute, than partway through training.
        raise FloatingPointError(
            f"{int(bad.item())} of {warmup + steps} speed-test steps gave a NaN/inf "
            f"loss (batch {cfg.batch_size}, amp={cfg.amp}). If only mixed precision is "
            "bad below, OVERRIDES = {'amp': False} avoids it, but is slower.\n"
            + explain_nonfinite(model, batch, cfg, device))
    peak = torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0
    return {"img_per_s": cfg.batch_size * steps / seconds, "peak_gb": peak / 1e9}


def measure(cfg, device, warmup: int = 8, steps: int = 15) -> dict:
    """Time one configuration; an out-of-memory failure is a result, not an error."""
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.cuda.reset_peak_memory_stats(device)
    trial = {"batch_size": cfg.batch_size, "channels_last": cfg.channels_last}
    try:
        trial.update(_timed_steps(cfg, device, warmup, steps))
    except torch.cuda.OutOfMemoryError:
        trial["oom"] = True
    # Outside the except block, so the traceback no longer holds the tensors.
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"  {trial}", flush=True)
    return trial


def choose(trials: list[dict], max_batch: int, total_gb: float) -> dict:
    """Smallest batch within ``NEAR_BEST`` of the fastest one allowed."""
    usable = [t for t in trials if not t.get("oom") and t["batch_size"] <= max_batch
              and (total_gb == 0 or t["peak_gb"] <= MAX_MEMORY * total_gb)]
    if not usable:
        raise RuntimeError(f"no batch size fits on this GPU: {trials}")
    best = max(t["img_per_s"] for t in usable)
    return min((t for t in usable if t["img_per_s"] >= NEAR_BEST * best),
               key=lambda t: (t["batch_size"], -t["img_per_s"]))


def loader_settings(batch_size: int, resolution: int, cpus: int,
                    shm_bytes: int | None, pixels: int | None = None) -> tuple[int, int]:
    """Use every CPU, but never queue more batches than ``/dev/shm`` can hold.

    ``pixels`` is the size of the largest frame, if it is not ``resolution`` square.
    Returns ``(num_workers, prefetch_factor)``. Workers pass batches through
    shared memory; filling it crashes training with a "Bus error".
    """
    batch_bytes = batch_size * 8 * (pixels or resolution**2) * 4  # 3 + 3 + 2 float32 channels
    for prefetch in (4, 2):
        workers = max(1, min(cpus - 2, 32))
        while workers > 0:
            # Validation adds up to 4 workers; allow one batch in flight for each.
            batches = (workers + min(workers, 4)) * (prefetch + 1)
            if shm_bytes is None or batches * batch_bytes <= 0.6 * shm_bytes:
                break
            workers -= 1
        if workers >= min(cpus - 2, 8):
            return workers, prefetch
    return workers, prefetch


def check_time(cfg, path: str, train_pairs: int, max_hours: float) -> float:
    """Estimate the training time from the speed test; refuse if it is too long."""
    with open(path) as fh:
        speed = json.load(fh)["chosen"]["img_per_s"]
    hours = cfg.epochs * train_pairs / speed / 3600
    print(f"Estimated training time for all {cfg.epochs} epochs: {hours:.1f} h at "
          f"{speed:.0f} img/s. Data loading and validation add to this.")
    if hours > max_hours:
        raise RuntimeError(f"training would take about {hours:.1f} h, over the "
                           f"MAX_HOURS limit of {max_hours:g}. Nothing was trained.")
    return hours


def tune(cfg, path: str, max_batch: int = 64,
         batches: tuple[int, ...] = (32, 48, 64, 96, 128), **timing):
    """Return ``cfg`` with the fastest settings for this machine.

    The choice is saved and reused, so every experiment on the same GPU trains
    with the same batch size and stays comparable.
    """
    device = resolve_device(cfg.device)
    if device.type == "cuda":
        gpu = torch.cuda.get_device_name(device)
        total_gb = torch.cuda.get_device_properties(device).total_memory / 1e9
    else:
        gpu, total_gb = "cpu", 0.0
    key = {"gpu": gpu, "max_batch": max_batch, "resolution": cfg.resolution,
           "base_ch": cfg.base_ch}
    if cfg.crop_size:  # left out otherwise, so saved squashed-run results still match
        key.update(crop_size=list(cfg.crop_size), corr_levels=cfg.corr_levels,
                   n_iters=cfg.n_iters, batches=list(batches))
    if cfg.residual_flow:  # a different model, so never reuse another run's speed
        key.update(residual_flow=True, corr_levels=cfg.corr_levels,
                   n_iters=cfg.n_iters, seq_weight=cfg.seq_weight, batches=list(batches))
    # v0.9 fields, only when they differ from the defaults, so saved results for
    # older runs still match.
    defaults = Config()
    for name in ("corr_mode", "norm", "loop_norm", "decoder_norm", "init_mode",
                 "init_window", "init_confidence", "init_margin", "fb_occlusion",
                 "joint_encoder", "max_disp"):
        if getattr(cfg, name) != getattr(defaults, name):
            key.update({name: getattr(cfg, name), "corr_levels": cfg.corr_levels,
                        "n_iters": cfg.n_iters, "batches": list(batches)})

    saved = None
    if os.path.exists(path):
        with open(path) as fh:
            saved = json.load(fh)
    if saved and saved["key"] == key:
        print(f"Reusing saved tuning from {path}")
    else:
        sizes = sorted(batches)
        first = [measure(replace(cfg, batch_size=sizes[0], channels_last=c),
                         device, **timing) for c in (False, True)]
        trials = list(first)
        while all(t.get("oom") for t in first) and sizes[0] > 1:
            sizes = [sizes[0] // 2]
            first = [measure(replace(cfg, batch_size=sizes[0], channels_last=c),
                             device, **timing) for c in (False, True)]
            trials += first
        layout = max(first, key=lambda t: t.get("img_per_s", 0.0))["channels_last"]
        for size in sizes[1:]:
            trials.append(measure(replace(cfg, batch_size=size, channels_last=layout),
                                  device, **timing))
            if trials[-1].get("oom"):
                break
        saved = {"key": key, "total_gb": total_gb, "trials": trials,
                 "chosen": choose(trials, max_batch, total_gb)}
        with open(path, "w") as fh:
            json.dump(saved, fh, indent=2)

    batch = saved["chosen"]["batch_size"]
    # Adam-style optimisers scale with the square root of the batch size.
    lr = cfg.lr * math.sqrt(batch / BASE_BATCH)
    # Validation frames are full size when training on crops, so allow for those.
    pixels = max(math.prod(cfg.train_size), math.prod(CHAIRS_SIZE)) if cfg.crop_size else None
    workers, prefetch = loader_settings(batch, cfg.resolution, available_cpus(),
                                        shm_free_bytes(), pixels)
    print(f"Using batch {batch}, lr {lr:.2e}, channels_last "
          f"{saved['chosen']['channels_last']}, {workers} workers x {prefetch} batches")
    if workers == 0:
        print("WARNING: /dev/shm is too small for data workers; loading will be slow")
    return replace(cfg, batch_size=batch, lr=lr, num_workers=workers,
                   prefetch_factor=prefetch,
                   channels_last=saved["chosen"]["channels_last"])
