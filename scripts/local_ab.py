"""Local A/B runs: train variants at small scale, score them, and compare.

Run from the repository root. Each variant is a preset plus overrides; the first
is the reference the others are compared with. Every run goes through
``flowww.train.run``, so runs continue after an interruption and finished runs
are only scored again.

Synthetic pairs (minutes; scored by motion and occlusion):

    python scripts/local_ab.py --dataset toy --out runs/local/toy_pyramid \\
        --variant ref=c2_residual_crops --variant p1=p1_pyramid_norm \\
        --set base_ch=48 --set crop_size=192,256 --set epochs=8 --set batch_size=8

A FlyingChairs subset from ``prepare.prepare_subset`` (scored at full size and on
enlarged pairs, ``zoom=2``):

    python scripts/local_ab.py --dataset chairs --data data/subset --out ... \\
        --variant ref=c2_residual_crops --variant p1=p1_pyramid_norm --seeds 42,43

A variant can carry its own overrides: ``--variant r6=r2_range:max_disp=6``.
Decision rule (fixed in the v0.9 plan): a change is kept only if it gains at
least twice the reference's seed-to-seed difference, overall or in the fastest
motion group, and no group is more than 3% worse.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import fields

import torch

from flowww.config import PRESETS, Config
from flowww.evaluate import load_for_eval
from flowww.train import _arg_type, run

GROUPS_TOY = ("all", "matched", "unmatched", "s0-10", "s10-40", "s40+")
COUNTS = (6, 12)
MAX_GROUP_LOSS = 3.0


def parse_value(name: str, text: str):
    """A ``Config`` field's value from text, using the field's annotation."""
    field = {f.name: f for f in fields(Config)}.get(name)
    if field is None:
        raise SystemExit(f"unknown Config field {name!r}")
    annotation = field.type if isinstance(field.type, str) else str(field.type)
    if text.lower() == "none":
        return None
    convert = _arg_type(annotation)
    if annotation.startswith("tuple"):
        return tuple(convert(x) for x in text.split(","))
    return convert(text)


def parse_overrides(items) -> dict:
    out = {}
    for item in items:
        key, _, value = item.partition("=")
        out[key.strip()] = parse_value(key.strip(), value.strip())
    return out


def parse_variant(text: str) -> tuple[str, str, dict]:
    name, _, rest = text.partition("=")
    base, _, extra = rest.partition(":")
    return name, base, parse_overrides([x for x in extra.split(";") if x])


def train_variant(name, base, overrides, common, seed, out_dir) -> str:
    run_name = f"{name}_s{seed}"
    folder = os.path.join(out_dir, run_name)
    if os.path.exists(os.path.join(folder, "final.pt")):
        print(f"{run_name}: already trained", flush=True)
        return folder
    if base not in PRESETS:
        raise SystemExit(f"unknown preset {base!r}; have {sorted(PRESETS)}")
    cfg = Config(**{**PRESETS[base], **common, **overrides, "name": run_name,
                    "seed": seed, "out_dir": out_dir, "auto_resume": True})
    print(f"{run_name}: training {base} with {overrides or 'no overrides'}", flush=True)
    run(cfg)
    return folder


def score_toy(folder, cfg: Config, n: int, workers: int) -> dict:
    from flowww.toy import score

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, _ = load_for_eval(os.path.join(folder, "final.pt"), device)
    kw = dict(n=n, size=cfg.train_size, max_motion=cfg.toy_max_motion,
              motion=cfg.toy_motion, fast_prob=cfg.toy_fast_prob,
              object_scale=cfg.toy_object_scale)
    return {str(k): score(model, iterations=COUNTS, main=k, workers=workers,
                          device=device, **kw)
            for k in COUNTS}


def score_chairs(folder, data: dict, workers: int) -> dict:
    from flowww.iters import check_counts

    out = {}
    for zoom in (1, 2):
        path = os.path.join(folder, f"local_counts_zoom{zoom}.json")
        result = check_counts(folder, data, path, COUNTS, batch_size=2 if zoom == 2 else 4,
                              workers=workers, zoom=zoom)
        out[f"zoom{zoom}"] = result["final"]
    return out


def rows(scores: dict, dataset: str) -> dict[str, float]:
    """Flatten one run's scores into ``{column: EPE}``."""
    out = {}
    if dataset == "toy":
        for k, r in scores.items():
            for g in GROUPS_TOY:
                if r["epe"][g] is not None:
                    out[f"{k}it {g}"] = r["epe"][g]
            out[f"{k}it size@s40+"] = r["pred_over_gt_magnitude"]["s40+"]
    else:
        for zoom, r in scores.items():
            for k, c in r["counts"].items():
                if int(k) not in COUNTS:
                    continue
                out[f"{zoom} {k}it all"] = c["epe"]
                for g, s in c["stratified"].items():
                    if s["pixels"]:
                        out[f"{zoom} {k}it {g}"] = s["epe"]
                out[f"{zoom} {k}it size>32"] = c["fast_size"]
    return out


def mean(values):
    values = [v for v in values if v is not None and math.isfinite(v)]
    return sum(values) / len(values) if values else float("nan")


def report(results: dict, dataset: str) -> str:
    """Mean over seeds, change against the reference, and the decision rule."""
    table = {name: {s: rows(r, dataset) for s, r in seeds.items()}
             for name, seeds in results.items()}
    names = list(table)
    ref = names[0]
    columns = list(next(iter(table[ref].values())))
    means = {n: {c: mean([table[n][s].get(c) for s in table[n]]) for c in columns}
             for n in names}
    out = [f"===== FLOWWW LOCAL A/B REPORT | {dataset} | reference {ref} =====",
           "EPE (lower is better) except size (predicted/true motion, 1.0 is right);"
           " mean over seeds", ""]
    width = max(len(c) for c in columns)
    out.append(f"{'':<{width}} " + " ".join(f"{n[:14]:>14}" for n in names))
    for c in columns:
        out.append(f"{c:<{width}} " + " ".join(f"{means[n][c]:14.4f}" for n in names))

    # The noise band: the largest relative difference between reference seeds.
    seeds = list(table[ref])
    noise = {}
    if len(seeds) > 1:
        for c in columns:
            vals = [table[ref][s][c] for s in seeds if table[ref][s].get(c) is not None]
            if vals and min(vals) > 0:
                noise[c] = 100 * (max(vals) / min(vals) - 1)
    out.append("")
    if noise:
        out.append("Reference seed-to-seed difference (%): " + json.dumps(
            {c: round(v, 2) for c, v in noise.items() if "size" not in c}))
    else:
        out.append("One reference seed: no noise band. Run --seeds with two or more.")

    headline = [c for c in columns if c.endswith(" all") and "size" not in c]
    fastest = [c for c in columns if c.endswith(("s40+", ">32")) and "size" not in c]
    for n in names[1:]:
        change = {c: 100 * (means[n][c] / means[ref][c] - 1) for c in columns
                  if "size" not in c and means[ref][c]}
        worst = max(change.values())
        gains = {c: -change[c] for c in headline + fastest if c in change}
        needed = {c: 2 * noise.get(c, 0.0) for c in gains}
        keep = (any(gains[c] > needed[c] for c in gains) and worst <= MAX_GROUP_LOSS
                and bool(noise))
        out.append(f"\n{n} VS {ref} (negative is better):")
        out.append("  " + "  ".join(f"{c} {v:+.2f}%" for c, v in change.items()))
        verdict = ("KEEP" if keep else
                   "NO NOISE BAND: run two reference seeds to decide" if not noise else
                   "DO NOT KEEP")
        out.append(f"  worst group {worst:+.2f}%; {verdict}")
    out.append("===== FLOWWW LOCAL A/B REPORT END =====")
    return "\n".join(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", choices=("toy", "chairs"), required=True)
    p.add_argument("--data", help="prepare_subset folder (chairs only)")
    p.add_argument("--out", required=True)
    p.add_argument("--variant", action="append", required=True,
                   help="name=preset[:field=value;field=value]; the first is the reference")
    p.add_argument("--set", action="append", default=[],
                   help="field=value for every variant, e.g. base_ch=48")
    p.add_argument("--seeds", default="42")
    p.add_argument("--val-pairs", type=int, default=256, help="toy validation pairs")
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args(argv)

    common = {"device": "auto", "num_workers": args.workers, **parse_overrides(args.set)}
    data = None
    if args.dataset == "toy":
        common["dataset"] = "toy"
    else:
        if not args.data:
            raise SystemExit("--data is required for chairs")
        data = {"data_root": os.path.join(args.data, "FlyingChairs_subset"),
                "split_file": os.path.join(args.data, "FlyingChairs_subset_train_val.txt")}
        common.update(dataset="chairs", **data)
    os.makedirs(args.out, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(",")]

    results: dict[str, dict] = {}
    for text in args.variant:
        name, base, overrides = parse_variant(text)
        results[name] = {}
        for seed in seeds:
            folder = train_variant(name, base, overrides, common, seed, args.out)
            cfg = Config.load(os.path.join(folder, "config.json"))
            results[name][str(seed)] = (score_toy(folder, cfg, args.val_pairs, args.workers)
                                        if data is None else
                                        score_chairs(folder, data, args.workers))
            with open(os.path.join(args.out, "results.json"), "w") as fh:
                json.dump(results, fh)
    text = report(results, args.dataset)
    with open(os.path.join(args.out, "report.txt"), "w") as fh:
        fh.write(text)
    print(text)
    return results


if __name__ == "__main__":
    sys.exit(main() and 0)
