"""Training entrypoint.

    python -m flowww.train --data-root /path/to/FlyingChairs_release
    python -m flowww.train --preset e2_seqloss --data-root ... --name e2

Designed to be launched on a GPU server. The loop itself lives in ``engine`` and
is exercised on synthetic tensors by the test suite, so it can be validated
without the dataset present.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import fields

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import checkpoint as ckpt_io
from .config import PRESETS, Config, preset
from .data import (FlyingChairsDataset, OpticalFlowAugmentor, discover_triplets,
                   seed_worker, split_triplets)
from .engine import (amp_enabled, explain_nonfinite, resolve_device, set_seed,
                     train_step, validate)
from .model import OpticalFlowNet
from .runtime import GpuMonitor

LOG_EVERY_S = 30.0


def build_model(cfg: Config, device):
    model = OpticalFlowNet(**cfg.model_kwargs()).to(device)
    if cfg.channels_last:
        model = model.to(memory_format=torch.channels_last)
    if cfg.compile:
        model = torch.compile(model)
    return model


def _toy_datasets(cfg: Config):
    """Synthetic training and validation pairs at the training size (flowww.toy)."""
    from .toy import VAL_SEED, ToyFlowDataset

    if any(n % 4 for n in cfg.train_size):
        raise ValueError(f"training size {cfg.train_size} must be divisible by 4")
    kw = dict(max_motion=cfg.toy_max_motion, motion=cfg.toy_motion,
              fast_prob=cfg.toy_fast_prob, object_scale=cfg.toy_object_scale)
    train = ToyFlowDataset(cfg.subset_size or 8000, cfg.train_size, seed=cfg.seed,
                           hflip_prob=cfg.hflip_prob, **kw)
    val = ToyFlowDataset(256, cfg.train_size, seed=VAL_SEED, **kw)
    print(f"Toy data: train {len(train):,} | val {len(val):,} at {cfg.train_size}")
    return train, val


def build_loaders(cfg: Config):
    if cfg.dataset not in ("chairs", "toy"):
        raise ValueError(f"unknown dataset {cfg.dataset!r}; expected chairs|toy")
    if cfg.dataset == "toy":
        train_set, val_set = _toy_datasets(cfg)
        return _loaders(cfg, train_set, val_set)
    triplets = discover_triplets(cfg.data_root, max_samples=cfg.subset_size)
    if not triplets:
        raise RuntimeError(f"no triplets found under {cfg.data_root!r}")
    train_t, val_t = split_triplets(triplets, cfg.val_fraction, cfg.split_file)
    print(f"Train {len(train_t):,} | Val {len(val_t):,}"
          f"{'  (official split)' if cfg.split_file else '  (last-fraction split)'}")

    if any(n % 4 for n in cfg.train_size):
        raise ValueError(f"training size {cfg.train_size} must be divisible by 4")
    augmentor = OpticalFlowAugmentor(
        output_size=cfg.train_size if cfg.crop_size else cfg.resolution,
        hflip_prob=cfg.hflip_prob,
        vflip_prob=cfg.vflip_prob,
        eraser_prob=cfg.eraser_prob,
        asymmetric_color_prob=cfg.asymmetric_color_prob,
        min_scale=cfg.crop_scale_range[0],
        max_scale=cfg.crop_scale_range[1],
        rng=np.random.default_rng(cfg.seed),  # workers are re-seeded individually
    )
    return _loaders(cfg, FlyingChairsDataset(train_t, augmentor, cfg.resolution),
                    FlyingChairsDataset(val_t, None, cfg.val_resolution))


def _loaders(cfg: Config, train_set, val_set):
    # Pinning is a CUDA transfer optimisation; on CPU it only emits a warning.
    def options(workers: int) -> dict:
        opts = dict(batch_size=cfg.batch_size, num_workers=workers,
                    pin_memory=resolve_device(cfg.device).type == "cuda",
                    persistent_workers=workers > 0)
        if workers > 0:
            opts.update(worker_init_fn=seed_worker,
                        prefetch_factor=cfg.prefetch_factor)
        return opts

    train_loader = DataLoader(
        train_set, shuffle=True, drop_last=True, generator=torch.Generator(),
        **options(cfg.num_workers))
    # Validation is small, so it does not need a second full set of workers.
    val_loader = DataLoader(val_set, shuffle=False, **options(min(cfg.num_workers, 4)))
    if len(train_loader) == 0:
        raise RuntimeError(f"batch_size {cfg.batch_size} exceeds the "
                           f"{len(train_set)} training samples")
    return train_loader, val_loader


def train_epoch(model, loader, optimizer, scaler, scheduler, cfg, device, epoch) -> dict:
    """Run one epoch and return its metrics.

    Running totals stay on the GPU and are read back only when a progress line
    is due, so logging does not make the GPU wait on every step.
    """
    model.train()
    # Reseeding per epoch gives a continued run the order it would have had.
    loader.generator.manual_seed(cfg.seed + epoch)
    total = torch.zeros(3, device=device)         # loss, epe, finite grad norm
    max_grad = torch.zeros((), device=device)
    bad_loss = torch.zeros((), device=device)
    bad_grad = torch.zeros((), device=device)
    bad_seen, steps_seen, data_wait = 0, 0, 0.0
    steps = len(loader)
    start = last_log = mark = time.perf_counter()

    for step, batch in enumerate(loader, 1):
        data_wait += time.perf_counter() - mark
        loss, e, grad = train_step(model, batch, optimizer, scaler, cfg, device,
                                   sync=False)
        scheduler.step()
        loss_ok, grad_ok = torch.isfinite(loss), torch.isfinite(grad)
        bad_loss += ~loss_ok
        bad_grad += ~grad_ok
        # Skipped steps are counted above; keep them out of the averages.
        total += torch.stack([torch.where(loss_ok, loss, 0.0),
                              torch.where(loss_ok, e, 0.0),
                              torch.where(grad_ok, grad, 0.0)]).float()
        max_grad = torch.maximum(max_grad, torch.where(grad_ok, grad, 0.0))

        now = time.perf_counter()
        if now - last_log >= LOG_EVERY_S or step == steps:
            last_log = now
            bad = int(bad_loss.item())
            # AMP legitimately skips the odd step, so judge at least ten at once.
            if step - steps_seen >= 10 or step == steps == bad:
                if bad - bad_seen == step - steps_seen:
                    raise FloatingPointError(
                        f"loss was NaN/inf on every step from {steps_seen + 1} to "
                        f"{step} of epoch {epoch} (lr "
                        f"{scheduler.get_last_lr()[0]:.2e}, AMP scale "
                        f"{scaler.get_scale()})\n"
                        + explain_nonfinite(model, batch, cfg, device))
                bad_seen, steps_seen = bad, step
            mean = (total / max(step - bad, 1)).tolist()
            print(f"  epoch {epoch}/{cfg.epochs} step {step}/{steps} "
                  f"loss {mean[0]:.3f} epe {mean[1]:.3f} "
                  f"{step * cfg.batch_size / (now - start):.0f} img/s "
                  f"lr {scheduler.get_last_lr()[0]:.1e}", flush=True)
        mark = time.perf_counter()

    seconds = time.perf_counter() - start
    n_bad_loss, n_bad_grad = int(bad_loss.item()), int(bad_grad.item())
    loss, e, grad = total.tolist()
    loss, e = (x / max(steps - n_bad_loss, 1) for x in (loss, e))
    grad /= max(steps - n_bad_grad, 1)
    return {"train_loss": loss, "train_epe": e, "grad_norm_mean": grad,
            "grad_norm_max": max_grad.item(), "bad_loss_steps": n_bad_loss,
            "bad_grad_steps": n_bad_grad, "train_s": seconds,
            "img_per_s": steps * cfg.batch_size / seconds,
            "data_wait_frac": data_wait / seconds}


def check_same_run(cfg: Config, meta: dict, steps_per_epoch: int, path: str) -> None:
    """Refuse to continue a checkpoint under different training settings."""
    # Settings added after a run was saved default to how that run behaved.
    old, new = {**Config().training_recipe(), **meta["recipe"]}, cfg.training_recipe()
    diff = {k: (old.get(k), new.get(k)) for k in sorted(old.keys() | new.keys())
            if old.get(k) != new.get(k)}
    if meta["steps_per_epoch"] != steps_per_epoch:
        diff["steps_per_epoch"] = (meta["steps_per_epoch"], steps_per_epoch)
    if diff:
        raise ValueError(f"{path} was trained with different settings "
                         f"(saved, requested): {diff}. Use a new run name.")


def run(cfg: Config) -> dict:
    set_seed(cfg.seed)
    device = resolve_device(cfg.device)
    out_dir = os.path.join(cfg.out_dir, cfg.name)
    os.makedirs(out_dir, exist_ok=True)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True  # input sizes are fixed

    print(f"Device {device} | AMP {amp_enabled(device, cfg.amp)} | out {out_dir}")

    train_loader, val_loader = build_loaders(cfg)
    model = build_model(cfg, device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params/1e6:.2f}M")

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay,
                                  fused=device.type == "cuda")
    best_epe = float("inf")
    last_path = os.path.join(out_dir, "last.pt")
    continuing = cfg.auto_resume and os.path.exists(last_path)
    if cfg.resume and not continuing:
        # Loads weights AND optimizer state, and raises on any mismatch.
        meta = ckpt_io.load_into(cfg.resume, model, optimizer=optimizer,
                                 map_location=device)
        best_epe = meta.get("val_epe", float("inf"))
        print(f"Resumed {cfg.resume} (epoch {meta.get('epoch')}, EPE {best_epe:.4f})")

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=cfg.lr, steps_per_epoch=len(train_loader),
        epochs=cfg.epochs, pct_start=cfg.pct_start, div_factor=cfg.div_factor,
        final_div_factor=cfg.final_div_factor, anneal_strategy="cos")
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled(device, cfg.amp))

    history = {"train_loss": [], "train_epe": [], "val_loss": [], "val_epe": []}
    epoch_log: list[dict] = []
    first_epoch = 1
    if continuing:
        # Unlike --resume, this restores the schedule and epoch counter too.
        meta = ckpt_io.load_into(last_path, model, optimizer=optimizer,
                                 map_location=device)
        check_same_run(cfg, meta, len(train_loader), last_path)
        scheduler.load_state_dict(meta["scheduler"])
        scaler.load_state_dict(meta["scaler"])
        history, epoch_log, best_epe = meta["history"], meta["epoch_log"], meta["best_epe"]
        first_epoch = meta["epoch"] + 1
        print(f"Continuing {last_path}: {meta['epoch']}/{cfg.epochs} epochs already "
              f"done, best EPE {best_epe:.4f}")
    # Written only once a continued run is known to match what is on disk.
    cfg.save(os.path.join(out_dir, "config.json"))

    for epoch in range(first_epoch, cfg.epochs + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        with GpuMonitor(enabled=device.type == "cuda") as monitor:
            row = train_epoch(model, train_loader, optimizer, scaler, scheduler,
                              cfg, device, epoch)
        val_start = time.perf_counter()
        val_loss, acc = validate(model, val_loader, cfg, device)
        row.update(
            epoch=epoch, val_loss=val_loss, val_epe=acc.epe,
            val_s=time.perf_counter() - val_start, lr=scheduler.get_last_lr()[0],
            amp_scale=scaler.get_scale(), stratified=acc.stratified(),
            gpu=monitor.summary(),
            peak_mem_gb=(torch.cuda.max_memory_reserved(device) / 1e9
                         if device.type == "cuda" else 0.0))
        epoch_log.append(row)
        for key in history:
            history[key].append(row[key])

        print(f"Epoch {epoch:3d} | train loss {row['train_loss']:.4f} "
              f"epe {row['train_epe']:.4f} | val loss {val_loss:.4f} epe {acc.epe:.4f} "
              f"| {row['img_per_s']:.0f} img/s, data wait {row['data_wait_frac']:.0%}")
        print(acc.report(), flush=True)
        # Written before the check below, so a failed epoch is in the report too.
        with open(os.path.join(out_dir, "epochs.json"), "w") as fh:
            json.dump(epoch_log, fh)
        if not math.isfinite(acc.epe):
            model.eval()
            raise FloatingPointError(
                f"validation EPE is {acc.epe} at epoch {epoch}\n"
                + explain_nonfinite(model, next(iter(val_loader)), cfg, device))

        if acc.epe < best_epe:
            best_epe = acc.epe
            ckpt_io.save(os.path.join(out_dir, "best.pt"), model, epoch=epoch,
                         config=cfg.to_dict(), optimizer=optimizer,
                         val_epe=best_epe, history=history)
            print(f"  new best {best_epe:.4f} -> {out_dir}/best.pt")
        ckpt_io.save(last_path, model, epoch=epoch, config=cfg.to_dict(),
                     optimizer=optimizer, val_epe=acc.epe, history=history,
                     extra={"scheduler": scheduler.state_dict(),
                            "scaler": scaler.state_dict(), "best_epe": best_epe,
                            "epoch_log": epoch_log, "recipe": cfg.training_recipe(),
                            "steps_per_epoch": len(train_loader)})

    ckpt_io.save(os.path.join(out_dir, "final.pt"), model, epoch=cfg.epochs,
                 config=cfg.to_dict(), optimizer=optimizer, val_epe=best_epe,
                 history=history)
    with open(os.path.join(out_dir, "history.json"), "w") as fh:
        json.dump(history, fh, indent=2)
    print(f"Done. Best val EPE {best_epe:.4f} px")
    return {"best_val_epe": best_epe, "history": history, "out_dir": out_dir}


def _to_bool(s: str) -> bool:
    return s.lower() in {"1", "true", "yes"}


def _arg_type(annotation: str):
    """Map a ``Config`` field annotation to an argparse ``type``.

    Deriving this from the annotation rather than from ``type(default)`` matters
    for the optional fields: ``subset_size`` defaults to ``None``, so the value's
    type says ``NoneType`` and the argument silently became a string.
    """
    if "bool" in annotation:
        return _to_bool
    if "float" in annotation:
        return float
    if "int" in annotation:
        return int
    return str


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train flowww on FlyingChairs")
    p.add_argument("--preset", choices=sorted(PRESETS),
                   help="named experiment preset (see flowww.config.PRESETS)")
    p.add_argument("--config", help="path to a saved config.json")
    # Every Config field is exposed so experiments need no code edits.
    for f in fields(Config):
        flag = f"--{f.name.replace('_', '-')}"
        annotation = f.type if isinstance(f.type, str) else str(f.type)
        if annotation.startswith("tuple"):
            # decoder_widths is channel counts, not weights: it must stay integral.
            length = annotation[: annotation.index("]")].count(",") + 1
            p.add_argument(flag, nargs=length, type=_arg_type(annotation))
        else:
            p.add_argument(flag, type=_arg_type(annotation))
    return p


def main(argv=None) -> dict:
    args = build_parser().parse_args(argv)
    if args.config:
        cfg = Config.load(args.config)
    elif args.preset:
        cfg = preset(args.preset)
    else:
        cfg = Config()
    for f in fields(Config):
        v = getattr(args, f.name, None)
        if v is not None and f.name not in {"preset", "config"}:
            setattr(cfg, f.name, tuple(v) if isinstance(v, list) else v)
    return run(cfg)


if __name__ == "__main__":
    main()
