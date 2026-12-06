"""Turn Sintel results into one pasteable report (standard library only)."""

from __future__ import annotations

import json
import math
import os
import time

from .runtime import MAX_REPORT_CHARS, _load, _num, _read, _tail, code_hash

GROUPS = ("all", "matched", "unmatched", "s0-10", "s10-40", "s40+")


def _observations(runs: dict) -> list[str]:
    """Leads worth checking, not conclusions."""
    out = []
    for name, run in runs.items():
        for render, modes in run["results"].items():
            for mode, r in modes.items():
                where, epe = f"{name} {render}/{mode}", r["epe"]["all"]
                if r["nonfinite_values"] or not math.isfinite(epe):
                    out.append(f"NON-FINITE PREDICTIONS: {where}")
                elif epe >= r["zero_flow_epe"]["all"]:
                    out.append(f"WORSE THAN ZERO FLOW: {where}")
            native = modes.get("native")
            if native is None:
                continue
            epe = native["epe"]["all"]
            best = min(modes, key=lambda m: modes[m]["epe"]["all"])
            if modes[best]["epe"]["all"] < 0.97 * epe:
                out.append(f"INPUT SIZE MATTERS: {name} {render} is better at {best} "
                           f"({_num(modes[best]['epe']['all'])}) than native ({_num(epe)})")
            longest = max(native["iter_sweep"], key=int)
            if native["iter_sweep"][longest] > 1.03 * epe:
                out.append(f"EXTRA ITERATIONS HURT: {name} {render}/native "
                           f"{_num(epe)} at {run['main_iterations']}, "
                           f"{_num(native['iter_sweep'][longest])} at {longest}")
    return out


def _compare(base: dict, other: dict) -> list[str]:
    out = []
    for render in base["results"]:
        for mode in base["results"][render]:
            a = base["results"][render][mode]
            b = other["results"].get(render, {}).get(mode)
            if b is None:
                continue
            change = {g: f"{100 * (b['epe'][g] / a['epe'][g] - 1):+.1f}%"
                      for g in GROUPS if a["epe"][g] and b["epe"][g] is not None}
            shared = a["scene_epe"].keys() & b["scene_epe"].keys()
            better = sum(b["scene_epe"][s] < a["scene_epe"][s] for s in shared)
            out.append(f"{render:5} {mode:11} {json.dumps(change)}  "
                       f"better in {better}/{len(shared)} scenes")
    return out


def build_sintel_report(work_dir: str, names: list[str]) -> str:
    state = _load(os.path.join(work_dir, "stages.json")) or {"stages": [], "notes": []}
    ok = {s["name"] for s in state["stages"] if s["status"] == "ok"}
    # Show only results from this Run All, never leftovers from an earlier one.
    runs = {n: r for n in names if f"eval_{n}" in ok
            and (r := _load(os.path.join(work_dir, "results", f"{n}.json")))}

    out = [f"===== FLOWWW SINTEL REPORT START | code {code_hash()} | "
           f"{time.strftime('%Y-%m-%d %H:%M')} =====", "\n## STAGES"]
    out += [f"{s['name']:<24} {s['status']:<12} {s['seconds']:6.0f}s  "
            f"{s.get('error', '').split(chr(10))[0]}" for s in state["stages"]]
    out += [f"NOTE: {n}" for n in state["notes"]]
    bad = [s for s in state["stages"] if s["status"] in ("failed", "interrupted", "running")]
    out.append("\n## THINGS TO CHECK")
    out += ([f"STAGE {s['status'].upper()}: {s['name']}" for s in bad]
            + _observations(runs)) or ["none detected automatically"]
    for s in bad:
        log = _read(os.path.join(work_dir, "logs", f"{s['name']}.log")) or ""
        if s.get("traceback"):
            log = log.replace(s["traceback"].strip(), "(traceback above)")
        out += [f"\n## TRACEBACK ({s['name']})", _tail(s.get("traceback", "none"), 60),
                f"\n## LAST LOG LINES ({s['name']})", _tail(log, 30)]

    out += ["\n## ENVIRONMENT", json.dumps(_load(os.path.join(work_dir, "environment.json"))),
            "\n## DATA", json.dumps(_load(os.path.join(work_dir, "data", "data_check.json")))]

    out.append("\n## MODELS")
    for name, r in runs.items():
        out.append(f"{name}: epoch {r['epoch']}, Chairs val EPE {_num(r['chairs_val_epe'], 4)}, "
                   f"seq_weight {r['seq_weight']}, {r['main_iterations']} iterations"
                   + (f" (trained {r['trained_iterations']})" if "trained_iterations" in r
                      else "") + ", "
                   f"corr_levels {r['arch']['corr_levels']}, base_ch {r['arch']['base_ch']}, "
                   f"residual_flow {r['arch'].get('residual_flow', False)}, "
                   f"sha {r['checkpoint_sha256']}, inputs (H, W) {json.dumps(r['input_hw'])}")

    out.append("\n## EPE IN FULL-SIZE PIXELS (headline: native / all)")
    out.append(f"{'model':<16} {'pass':<5} {'input':<11} "
               + " ".join(f"{g:>9}" for g in GROUPS) + "    >1px   >3px   >5px  size@s40+")
    for name, run in runs.items():
        for render, modes in run["results"].items():
            for mode, r in modes.items():
                o = r["outlier_frac"]
                out.append(
                    f"{name[:16]:<16} {render:<5} {mode:<11} "
                    + " ".join(f"{_num(r['epe'][g]):>9}" for g in GROUPS)
                    + f"  {o['>1px']:6.1%} {o['>3px']:6.1%} {o['>5px']:6.1%}"
                    + f"  {_num(r['pred_over_gt_magnitude']['s40+'], 2):>9}")
    if runs:
        r = next(iter(next(iter(runs.values()))["results"]["clean"].values()))
        for label, key, digits in (("(zero flow)", "zero_flow_epe", 3),
                                   ("(pixel share)", "pixel_fraction", 3)):
            out.append(f"{label:<34} " + " ".join(f"{_num(r[key][g], digits):>9}"
                                                  for g in GROUPS))

    out.append("\n## EPE BY ITERATIONS (full-size pixels)")
    for name, run in runs.items():
        for render, modes in run["results"].items():
            for mode, r in modes.items():
                out.append(f"{name} {render}/{mode}: "
                           + json.dumps({k: round(v, 3) for k, v in r["iter_sweep"].items()}))

    out.append("\n## RUNNING-ESTIMATE EPE AFTER EACH ITERATION (native input, 1/4-size pixels)")
    for name, run in runs.items():
        for render, modes in run["results"].items():
            if "native" in modes:
                out.append(f"{name} {render}: " + json.dumps(
                    [round(v, 2) for v in modes["native"]["coarse_epe_by_iter"]]))

    names_ok = list(runs)
    for other in names_ok[1:]:
        out.append(f"\n## {other} VS {names_ok[0]} (EPE change; negative is better)")
        out += _compare(runs[names_ok[0]], runs[other])

    out.append("\n## EPE BY SCENE (native; clean / final)")
    if runs:
        out.append(f"{'scene':<12} " + " ".join(f"{n[:16]:>17}" for n in runs))
        tables = {n: [r["results"][p].get("native", {}).get("scene_epe", {})
                      for p in ("clean", "final")] for n, r in runs.items()}
        for scene in sorted({s for t in tables.values() for s in t[0]}):
            out.append(f"{scene:<12} " + " ".join(
                f"{_num(c.get(scene), 2) + ' / ' + _num(f.get(scene), 2):>17}"
                for c, f in tables.values()))

    text = "\n".join(out)
    if len(text) > MAX_REPORT_CHARS:
        keep = (MAX_REPORT_CHARS - 100) // 2
        text = text[:keep] + "\n... [middle of report shortened] ...\n" + text[-keep:]
    text += "\n===== FLOWWW SINTEL REPORT END ====="
    with open(os.path.join(work_dir, "report.txt"), "w") as fh:
        fh.write(text)
    return text
