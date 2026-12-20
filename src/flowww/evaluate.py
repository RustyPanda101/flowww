"""Evaluation entrypoint.

    python -m flowww.evaluate --checkpoint runs/baseline/best.pt --data-root ...
    python -m flowww.evaluate --checkpoint ... --iter-sweep 4,6,8,12,16,24

Reports mean EPE **and** EPE stratified by ground-truth flow magnitude. The
stratified breakdown is what distinguishes "generally imprecise" from "fails on
large displacements" -- the two hypotheses that the sequence loss (E2) and the
correlation pyramid (E5) respectively address.
"""

from __future__ import annotations

import argparse
import json
import os

import torch
from torch.utils.data import DataLoader

from .checkpoint import load_into
from .config import Config
from .data import FlyingChairsDataset, discover_triplets, split_triplets
from .engine import amp_enabled, model_inputs, resolve_device, validate
from .metrics import bin_labels, DEFAULT_BINS
from .model import OpticalFlowNet
from .ops import resize_flow


def load_for_eval(checkpoint: str, device, overrides: dict | None = None):
    """Rebuild a model from a checkpoint's stored config and load its weights.

    Accepts both this package's config format and the legacy notebook format
    (upper-case ``BASE_CH`` keys, ``_orig_mod.``-prefixed parameter names).
    """
    raw = torch.load(checkpoint, map_location="cpu", weights_only=False)
    stored = raw.get("config", {}) or {}
    legacy = {
        "base_ch": stored.get("BASE_CH"), "max_disp": stored.get("MAX_DISP"),
        "n_iters": stored.get("N_GRU_ITERS"), "resolution": stored.get("RESOLUTION"),
    }
    arch = {
        "base_ch": stored.get("base_ch") or legacy["base_ch"] or 96,
        "max_disp": stored.get("max_disp") or legacy["max_disp"] or 4,
        "n_iters": stored.get("n_iters") or legacy["n_iters"] or 6,
        "corr_levels": stored.get("corr_levels", 1),
        "norm": stored.get("norm", "batch"),
        "residual_flow": bool(stored.get("residual_flow", False)),
        # Omitting this silently rebuilt the decoder at its default widths, so a
        # checkpoint trained with any other widths could not be evaluated at all.
        "decoder_widths": tuple(stored.get("decoder_widths") or (64, 32, 16)),
        # v0.9 fields; checkpoints saved before them were trained as the defaults.
        "corr_mode": stored.get("corr_mode", "legacy"),
        "loop_norm": stored.get("loop_norm") or stored.get("norm", "batch"),
        "decoder_norm": stored.get("decoder_norm") or stored.get("norm", "batch"),
        "init_mode": stored.get("init_mode", "zero"),
        "init_window": int(stored.get("init_window", 0)),
        "init_confidence": bool(stored.get("init_confidence", False)),
        "init_margin": stored.get("init_margin"),
        "fb_occlusion": bool(stored.get("fb_occlusion", False)),
    }
    arch.update(overrides or {})
    model = OpticalFlowNet(**arch).to(device)
    load_into(checkpoint, model, map_location=device, strict=True)
    model.eval()
    resolution = stored.get("resolution") or legacy["resolution"] or 256
    return model, arch, resolution


def build_val_loader(cfg: Config):
    triplets = discover_triplets(cfg.data_root, max_samples=cfg.subset_size)
    _, val = split_triplets(triplets, cfg.val_fraction, cfg.split_file)
    return DataLoader(
        FlyingChairsDataset(val, None, cfg.val_resolution),
        batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)


@torch.no_grad()
def error_profile(model, loader, cfg, device) -> dict:
    """Describe *how* the model is wrong, not just by how much.

    Covers prediction-vs-truth magnitude per stratum (compressed flow shows up
    as a ratio below 1), outlier rates, directional bias, the all-zero-flow
    baseline, and the per-iteration coarse EPE (is the recurrence converging?).
    """
    edges = [0.0, *DEFAULT_BINS, float("inf")]
    mags = [[0.0, 0.0] for _ in edges[:-1]]
    pixels = nonfinite = 0
    zero_epe, bias = 0.0, torch.zeros(2, dtype=torch.float64)
    outliers, coarse, per_image = {1: 0, 3: 0, 5: 0}, {}, []

    for batch in loader:
        img1, img2, gt = (t.to(device, non_blocking=True) for t in batch)
        with torch.autocast(device_type=device.type, enabled=amp_enabled(device, cfg.amp)):
            out = model(*model_inputs(img1, img2, cfg), return_coarse=True)
        pred = out.final.float()
        nonfinite += int((~torch.isfinite(pred)).sum())
        err = (pred - gt).norm(dim=1)
        gt_mag, pred_mag = gt.norm(dim=1), pred.norm(dim=1)
        pixels += err.numel()
        zero_epe += gt_mag.sum().item()
        bias += (pred - gt).sum(dim=(0, 2, 3)).double().cpu()
        per_image += err.mean(dim=(1, 2)).tolist()
        for px in outliers:
            outliers[px] += int((err > px).sum())
        for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
            sel = (gt_mag >= lo) & (gt_mag < hi)
            mags[i][0] += pred_mag[sel].sum().item()
            mags[i][1] += gt_mag[sel].sum().item()
        for i, flow in enumerate(out.coarse_flows):
            gt_c = resize_flow(gt, *flow.shape[-2:])
            e = (flow.float() - gt_c).norm(dim=1)
            s, n = coarse.get(i, (0.0, 0))
            coarse[i] = (s + e.sum().item(), n + e.numel())

    ranked = sorted(per_image)
    worst = sorted(range(len(per_image)), key=lambda i: -per_image[i])[:5]
    return {
        "zero_flow_epe": zero_epe / pixels,
        "bias_uv": (bias / pixels).tolist(),
        "outlier_frac": {f">{k}px": v / pixels for k, v in outliers.items()},
        "pred_over_gt_magnitude": {
            label: (p / g if g else None)
            for label, (p, g) in zip(bin_labels(), mags)},
        "coarse_epe_by_iter_quarter_res": [s / n for s, n in coarse.values()],
        "per_image_epe": {f"p{q}": ranked[min(len(ranked) - 1, len(ranked) * q // 100)]
                          for q in (10, 50, 90, 99)},
        "worst_val_images": [[i, per_image[i]] for i in worst],
        "nonfinite_predictions": nonfinite,
    }


def diagnose(run_dir: str, sweep=(2, 4, 6, 8, 12)) -> dict:
    """Score a finished run's ``best.pt`` and write ``eval.json`` beside it."""
    cfg = Config.load(os.path.join(run_dir, "config.json"))
    device = resolve_device(cfg.device)
    path = os.path.join(run_dir, "best.pt")
    model, arch, _ = load_for_eval(path, device)
    if cfg.channels_last:
        model = model.to(memory_format=torch.channels_last)
    meta = torch.load(path, map_location="cpu", weights_only=False)
    cfg.num_workers = min(cfg.num_workers, 8)
    loader = build_val_loader(cfg)

    _, acc = validate(model, loader, cfg, device)
    print(f"best.pt (epoch {meta['epoch']}):\n{acc.report()}", flush=True)
    model.eval()  # validate() leaves the model in train mode
    result = {"best_epoch": meta["epoch"], "stored_val_epe": meta["val_epe"],
              "val_epe": acc.epe, "stratified": acc.stratified(),
              "profile": error_profile(model, loader, cfg, device), "iter_sweep": {}}
    for n in sorted({*sweep, arch["n_iters"]}):
        result["iter_sweep"][str(n)] = validate(model, loader, cfg, device, n_iters=n)[1].epe
        print(f"  {n:>2} iterations: EPE {result['iter_sweep'][str(n)]:.4f}", flush=True)
    with open(os.path.join(run_dir, "eval.json"), "w") as fh:
        json.dump(result, fh, indent=2)
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description="Evaluate a flowww checkpoint")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data-root", default="FlyingChairs_release")
    p.add_argument("--split-file", default=None,
                   help="FlyingChairs_train_val.txt for the official split")
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="auto")
    p.add_argument("--iter-sweep", default=None,
                   help="comma-separated iteration counts, e.g. 4,6,8,12,16,24 (E3)")
    p.add_argument("--json-out", default=None)
    args = p.parse_args(argv)

    device = resolve_device(args.device)
    model, arch, resolution = load_for_eval(args.checkpoint, device)
    print(f"Loaded {args.checkpoint}\n  arch: {arch}\n  device: {device}")

    stored = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    crop = (stored.get("config") or {}).get("crop_size")  # if set, score full size
    cfg = Config(data_root=args.data_root, split_file=args.split_file, crop_size=crop,
                 val_fraction=args.val_fraction, batch_size=args.batch_size,
                 num_workers=args.num_workers, resolution=resolution,
                 device=str(device), amp=False)
    loader = build_val_loader(cfg)

    sweep = ([int(x) for x in args.iter_sweep.split(",")]
             if args.iter_sweep else [arch["n_iters"]])

    results = {}
    for n in sweep:
        _, acc = validate(model, loader, cfg, device, n_iters=n)
        results[n] = {"epe": acc.epe, "stratified": acc.stratified()}
        print(f"\n--- n_iters = {n} ---")
        print(acc.report())

    if len(sweep) > 1:
        print("\n=== iteration sweep (E3) ===")
        for n, r in results.items():
            print(f"  {n:>3} iters : EPE {r['epe']:.4f}")
        best = min(results, key=lambda n: results[n]["epe"])
        print(f"  best: {best} iterations")

    if args.json_out:
        with open(args.json_out, "w") as fh:
            json.dump({"checkpoint": args.checkpoint, "arch": arch,
                       "results": {str(k): v for k, v in results.items()}}, fh, indent=2)
        print(f"\nWrote {args.json_out}")
    return results


if __name__ == "__main__":
    main()
