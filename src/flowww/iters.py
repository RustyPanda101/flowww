"""Choose a trained model's inference iteration count on full-size FlyingChairs.

The rule was fixed before any result was seen: a count qualifies against the
trained one only if overall EPE is at least 3% lower, no motion group is more
than 3% worse, and at least 353/640 images improve. Among qualifying counts the
smallest within 1% of the best is chosen.

Every count comes from one forward pass (``sintel.flows_by_iteration``), at
``native`` size, in fp32 and full-size pixels, exactly as ``fullsize.score``.
"""

from __future__ import annotations

import json
import os
import time

import torch
from torch.utils.data import DataLoader

from .data import FlyingChairsDataset, discover_triplets, split_triplets
from .engine import resolve_device
from .evaluate import load_for_eval
from .fullsize import zoom_batch
from .metrics import DEFAULT_BINS, EPEAccumulator
from .ops import normalize_imgs
from .runtime import _load, _read, _tail, code_hash
from .sintel import find_checkpoint, input_size, predict

CANDIDATES = (6, 8, 12, 16)
MIN_GAIN = 3.0        # % lower overall EPE needed to qualify
MAX_GROUP_LOSS = 3.0  # % worse allowed in any motion group
MIN_WINS = 353        # of 640 images
NEAR_BEST = 1.0       # % of the best qualifying EPE within which the smallest wins


def _loader(data: dict, batch_size: int, workers: int, device) -> DataLoader:
    triplets = discover_triplets(data["data_root"], verbose=False)
    _, val = split_triplets(triplets, split_file=data["split_file"])
    return DataLoader(FlyingChairsDataset(val, None, None), batch_size=batch_size,
                      num_workers=workers, pin_memory=device.type == "cuda")


@torch.inference_mode()
def _speed(model, loader, device, counts, channels_last: bool, batches: int) -> dict:
    """Milliseconds per pair at each count, full forward pass, native size."""
    fmt = torch.channels_last if channels_last else torch.contiguous_format
    pairs = []
    for i, (img1, img2, _) in enumerate(loader):
        if i >= batches:
            break
        pairs.append(tuple(normalize_imgs(x.to(device)).contiguous(memory_format=fmt)
                           for x in (img1, img2)))
    out = {}
    for n in counts:
        model(*pairs[0], n_iters=n)                    # warm-up
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        for img1, img2 in pairs:
            model(img1, img2, n_iters=n)
        if device.type == "cuda":
            torch.cuda.synchronize()
        out[str(n)] = 1000 * (time.perf_counter() - start) / sum(p[0].shape[0] for p in pairs)
    return out


@torch.inference_mode()
def score_counts(checkpoint: str, loader, device, counts=CANDIDATES,
                 speed_batches: int = 10, zoom: int = 1) -> dict:
    """Score one checkpoint at every count in ``counts``.

    ``zoom=2`` scores enlarged pairs (``fullsize.zoom_batch``), in enlarged pixels.
    """
    path = find_checkpoint(checkpoint)
    meta = torch.load(path, map_location="cpu", weights_only=False)
    channels_last = bool((meta.get("config") or {}).get("channels_last"))
    model, arch, _ = load_for_eval(path, device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    counts = tuple(sorted({*counts, arch["n_iters"]}))

    accs = {n: EPEAccumulator() for n in counts}
    fast = {n: [0.0, 0.0] for n in counts}
    per_image = {n: [] for n in counts}
    nonfinite = {n: 0 for n in counts}
    for img1, img2, gt in loader:
        img1, img2, gt = zoom_batch(
            *(t.to(device, non_blocking=True) for t in (img1, img2, gt)), zoom)
        gt_mag = gt.norm(dim=1)
        top = gt_mag >= DEFAULT_BINS[-1]
        flows, _ = predict(model, img1, img2, "native", counts, channels_last)
        for n, flow in flows.items():
            nonfinite[n] += int((~torch.isfinite(flow)).sum())
            accs[n].update(flow, gt)
            fast[n][0] += flow.norm(dim=1)[top].sum().item()
            fast[n][1] += gt_mag[top].sum().item()
            per_image[n] += (flow - gt).norm(dim=1).mean(dim=(1, 2)).tolist()
    return {"epoch": meta.get("epoch"), "trained_iterations": arch["n_iters"],
            "zoom": zoom,
            "input_hw": list(input_size("native", *gt.shape[-2:])),
            "speed_ms_per_pair": _speed(model, loader, device, counts, channels_last,
                                        speed_batches),
            "counts": {str(n): {"epe": accs[n].epe, "stratified": accs[n].stratified(),
                                "fast_size": fast[n][0] / fast[n][1] if fast[n][1] else None,
                                "nonfinite": nonfinite[n], "per_image": per_image[n]}
                       for n in counts}}


def _pct(new: float, old: float) -> float:
    """Percent change, rounded to two decimals as the report prints it."""
    return round(100 * (new / old - 1), 2)


def decide(result: dict) -> dict:
    """Apply the 22.18 rule to one checkpoint's result."""
    base = str(result["trained_iterations"])
    b = result["counts"][base]
    rows = {}
    for n, r in result["counts"].items():
        if n == base:
            continue
        groups = {g: _pct(r["stratified"][g]["epe"], b["stratified"][g]["epe"])
                  for g in b["stratified"] if b["stratified"][g]["pixels"]}
        wins = sum(x < y for x, y in zip(r["per_image"], b["per_image"]))
        change = _pct(r["epe"], b["epe"])
        checks = {"overall": change <= -MIN_GAIN,
                  "groups": all(v <= MAX_GROUP_LOSS for v in groups.values()),
                  "images": wins >= MIN_WINS,
                  "finite": r["nonfinite"] == 0}
        rows[n] = {"change": change, "groups": groups, "wins": wins,
                   "images": len(r["per_image"]), "checks": checks,
                   "qualifies": all(checks.values())}
    good = {n: result["counts"][n]["epe"] for n, row in rows.items() if row["qualifies"]}
    if good:
        best = min(good.values())
        chosen = min((n for n, e in good.items() if e <= best * (1 + NEAR_BEST / 100)),
                     key=int)
    else:
        chosen = base
    return {"base": base, "rows": rows, "chosen": chosen}


def check_counts(run_dir: str, data: dict, out_path: str, counts=CANDIDATES,
                 batch_size: int = 16, workers: int = 8, device: str = "auto",
                 zoom: int = 1) -> dict:
    """Score ``final.pt`` (decides) and ``best.pt`` (reported) and save the results."""
    for which in ("final", "best"):            # check both before scoring either
        find_checkpoint(os.path.join(run_dir, f"{which}.pt"))
    dev = resolve_device(device)
    loader = _loader(data, batch_size, workers, dev)
    if os.path.exists(out_path):
        os.remove(out_path)                    # never report an earlier session's numbers
    results = {}
    for which in ("final", "best"):
        r = score_counts(os.path.join(run_dir, f"{which}.pt"), loader, dev, counts,
                         zoom=zoom)
        results[which] = r
        print(f"{which}.pt (epoch {r['epoch']}): " + ", ".join(
            f"{n}: {v['epe']:.4f}" for n, v in r["counts"].items()), flush=True)
    with open(out_path + ".tmp", "w") as fh:
        json.dump(results, fh)
    os.replace(out_path + ".tmp", out_path)
    return results


def _table(r: dict) -> list[str]:
    base = str(r["trained_iterations"])
    labels = list(r["counts"][base]["stratified"])
    out = [f"{'iters':>5} {'EPE':>8} " + " ".join(f"{g:>8}" for g in labels)
           + f" {'size>32':>8} {'ms/pair':>8} {'nonfinite':>9}"]
    for n, c in r["counts"].items():
        out.append(f"{n:>5} {c['epe']:8.4f} "
                   + " ".join(f"{c['stratified'][g]['epe']:8.3f}" for g in labels)
                   + f" {c['fast_size'] or float('nan'):8.3f}"
                   + f" {r['speed_ms_per_pair'][n]:8.2f} {c['nonfinite']:9d}")
    d = decide(r)
    out.append(f"Against {base} iterations (two-decimal %, negative is better):")
    for n, row in d["rows"].items():
        failed = [k for k, ok in row["checks"].items() if not ok]
        out.append(f"  {n:>2}: EPE {row['change']:+.2f}%  "
                   + "  ".join(f"{g} {v:+.2f}%" for g, v in row["groups"].items())
                   + f"; better on {row['wins']}/{row['images']} images; "
                   + ("QUALIFIES" if row["qualifies"] else "fails: " + ", ".join(failed)))
    return out


def build_iteration_report(work_dir: str, run_name: str) -> str:
    """Report this session's results only, with any failed stage's traceback."""
    state = _load(os.path.join(work_dir, "stages.json")) or {"stages": [], "notes": []}
    out = [f"===== FLOWWW ITERATION REPORT START | run {run_name} | code {code_hash()} | "
           f"{time.strftime('%Y-%m-%d %H:%M')} =====", "\n## STAGES"]
    out += [f"{s['name']:<12} {s['status']:<12} {s['seconds']:6.0f}s  "
            f"{s.get('error', '').split(chr(10))[0]}" for s in state["stages"]]
    out += [f"NOTE: {n}" for n in state["notes"]]
    for s in state["stages"]:
        if s["status"] in ("failed", "interrupted", "running"):
            log = _read(os.path.join(work_dir, "logs", f"{s['name']}.log")) or ""
            out += [f"\n## TRACEBACK ({s['name']})", _tail(s.get("traceback", "none"), 60),
                    f"\n## LAST LOG LINES ({s['name']})", _tail(log, 30)]
    out += ["\n## ENVIRONMENT", json.dumps(_load(os.path.join(work_dir, "environment.json")))]

    ok = {s["name"] for s in state["stages"] if s["status"] == "ok"}
    results = _load(os.path.join(work_dir, "iterations.json")) if "score" in ok else None
    if results:
        out.append("\nFull-size FlyingChairs validation, native input, fp32, full-size pixels. "
                   "Selection rule: see flowww.iters; final.pt decides.")
        for which, r in results.items():
            out.append(f"\n## {which}.pt (epoch {r['epoch']}, trained with "
                       f"{r['trained_iterations']} iterations, input {r['input_hw']})")
            out += _table(r)
        d = decide(results["final"])
        base = d["base"]
        out.append("\nDECISION (final.pt): " + (f"use {d['chosen']} iterations"
                   if d["chosen"] != base else f"keep {base} iterations (nothing qualifies)"))
        b = decide(results["best"])
        out.append(f"best.pt would give {b['chosen']} (reported only, does not decide)")
    else:
        out.append("\nNO RESULTS from this session. See the stages above.")
    out.append("===== FLOWWW ITERATION REPORT END =====")
    return "\n".join(out)


# --- two runs at the same count -------------------------------------------------

def compare_runs(new: dict, old: dict, count: int) -> dict:
    """Compare two runs' ``check_counts`` results (``final.pt``) at the same count.

    Percentages are two-decimal, negative is better; a win is a strictly lower
    per-image EPE. Fails if either run lacks the count or they scored different images.
    """
    key = str(count)
    a, b = new["final"]["counts"].get(key), old["final"]["counts"].get(key)
    if a is None or b is None:
        raise KeyError(f"both runs need a score at {count} iterations")
    if len(a["per_image"]) != len(b["per_image"]):
        raise ValueError(f"the runs scored {len(a['per_image'])} and "
                         f"{len(b['per_image'])} images")
    groups = {g: _pct(a["stratified"][g]["epe"], b["stratified"][g]["epe"])
              for g in b["stratified"] if b["stratified"][g]["pixels"]}
    return {"change": _pct(a["epe"], b["epe"]), "groups": groups,
            "wins": sum(x < y for x, y in zip(a["per_image"], b["per_image"])),
            "images": len(b["per_image"])}


def _pair_dir(work_dir: str, new_run: str) -> str:
    return os.path.join(work_dir, f"iters_{new_run}")


def check_pair(work_dir: str, new_run: str, old_run: str, data: dict,
               counts=CANDIDATES, **options) -> dict:
    """Score both runs at every count. Writes only to ``work_dir/iters_<new_run>/``."""
    for name in (new_run, old_run):            # check both before scoring either
        for which in ("final", "best"):
            find_checkpoint(os.path.join(work_dir, "runs", name, f"{which}.pt"))
    out_dir = _pair_dir(work_dir, new_run)
    os.makedirs(out_dir, exist_ok=True)
    return {name: check_counts(os.path.join(work_dir, "runs", name), data,
                               os.path.join(out_dir, f"{name}.json"), counts, **options)
            for name in (new_run, old_run)}


def build_pair_report(work_dir: str, new_run: str, old_run: str,
                      counts=(6, 12)) -> str:
    """Both runs' iteration tables and a same-count comparison at each of ``counts``.

    Reads the ``iterations`` stage from ``work_dir/stages.json``; prints no verdict.
    """
    state = _load(os.path.join(work_dir, "stages.json")) or {"stages": [], "notes": []}
    stage = next((s for s in state["stages"] if s["name"] == "iterations"), None)
    out = [f"===== FLOWWW PAIR ITERATION REPORT START | {new_run} VS {old_run} | "
           f"code {code_hash()} | {time.strftime('%Y-%m-%d %H:%M')} ====="]
    if stage is None:
        out.append("iterations: not run in this session")
    else:
        out.append(f"{stage['name']:<12} {stage['status']:<12} {stage['seconds']:6.0f}s  "
                   f"{stage.get('error', '').split(chr(10))[0]}")
        if stage["status"] in ("failed", "interrupted", "running"):
            log = _read(os.path.join(work_dir, "logs", "iterations.log")) or ""
            out += ["\n## TRACEBACK (iterations)", _tail(stage.get("traceback", "none"), 60),
                    "\n## LAST LOG LINES (iterations)", _tail(log, 30)]

    folder = _pair_dir(work_dir, new_run)
    results = ({n: _load(os.path.join(folder, f"{n}.json")) for n in (new_run, old_run)}
               if stage and stage["status"] == "ok" else {})
    if results and all(results.values()):
        out.append("\nFull-size FlyingChairs validation, native input, fp32, full-size "
                   "pixels, final.pt unless stated.")
        for name, r in results.items():
            f = r["final"]
            out.append(f"\n## {name} final.pt (epoch {f['epoch']}, trained with "
                       f"{f['trained_iterations']} iterations, input {f['input_hw']})")
            out += _table(f)
            d, b = decide(f), decide(r["best"])
            out.append(f"Count rule (final.pt): {d['chosen']} iterations; "
                       f"best.pt would give {b['chosen']} (reported only)")
        out.append("")
        new, old = results[new_run], results[old_run]
        for n in counts:
            try:
                c = compare_runs(new, old, n)
            except (KeyError, ValueError) as exc:
                out.append(f"SAME COUNT {n}: not available ({exc})")
                continue
            groups = "  ".join(f"{g}px {v:+.2f}%" for g, v in c["groups"].items())
            out.append(f"SAME COUNT {n}: {new_run} VS {old_run}, final.pt, negative is "
                       f"better: EPE {c['change']:+.2f}%  {groups}; better on "
                       f"{c['wins']}/{c['images']} images")
    else:
        out.append("\nNO RESULTS from this session. See the stage above.")
    out.append("===== FLOWWW PAIR ITERATION REPORT END =====")
    return "\n".join(out)
