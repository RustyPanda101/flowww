"""Run notebook stages safely and turn the results into one pasteable report.

Standard library only, so the report still works when torch or OpenCV is what
broke. A failed stage is recorded instead of raised: an exception would stop
Jupyter's "Run All" before it reached the report cell.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import traceback

MAX_REPORT_CHARS = 24_000


# --- machine information ------------------------------------------------------

def _read(path: str) -> str | None:
    try:
        with open(path) as fh:
            return fh.read().strip()
    except (OSError, UnicodeDecodeError):
        return None


def available_cpus() -> int:
    """CPUs this process may use; ``os.cpu_count`` ignores container limits."""
    count = len(os.sched_getaffinity(0))
    quota = (_read("/sys/fs/cgroup/cpu.max") or "").split()
    if len(quota) == 2 and quota[0] != "max":
        count = min(count, max(1, int(quota[0]) // int(quota[1])))
    return count


def shm_free_bytes() -> int | None:
    try:
        return shutil.disk_usage("/dev/shm").free
    except OSError:
        return None


def _nvidia_smi(fields: str) -> list[str] | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "-i", "0", f"--query-gpu={fields}",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True).stdout
        return [x.strip() for x in out.splitlines()[0].split(",")]
    except (OSError, subprocess.SubprocessError, IndexError):
        return None


class GpuMonitor:
    """Sample GPU utilisation and power in the background."""

    FIELDS = ("utilization.gpu", "power.draw", "temperature.gpu", "clocks.sm")

    def __init__(self, enabled: bool = True, interval: float = 5.0):
        self.enabled, self.interval = enabled, interval
        self.samples: list[list[float]] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.wait(self.interval):
            row = _nvidia_smi(",".join(self.FIELDS))
            if row is None:
                return
            try:
                self.samples.append([float(x) for x in row])
            except ValueError:  # "[N/A]" on some virtual GPUs
                return

    def __enter__(self):
        if self.enabled:
            self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        if self.enabled:
            self._thread.join(timeout=15)

    def summary(self) -> dict:
        if not self.samples:
            return {}
        cols = list(zip(*self.samples))
        util, power, temp, clock = (sum(c) / len(c) for c in cols)
        return {"util": util, "power_w": power, "temp_c": temp, "clock_mhz": clock}


def code_hash() -> str:
    """Short fingerprint of the package, so a report names the code it ran."""
    folder = os.path.dirname(os.path.abspath(__file__))
    digest = hashlib.sha256()
    for name in sorted(os.listdir(folder)):
        if name.endswith(".py"):
            with open(os.path.join(folder, name), "rb") as fh:
                digest.update(name.encode() + b"\0" + fh.read())
    return digest.hexdigest()[:12]


def check_environment(work_dir: str, require_gpu: bool = True) -> dict:
    """Record the machine's details and prove the GPU can actually compute."""
    gb = 1e9
    shm, mem = shm_free_bytes(), _read("/sys/fs/cgroup/memory.max")
    host = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    info = {
        "python": platform.python_version(), "cpus": available_cpus(),
        "ram_gb": round(min(host, int(mem)) / gb if (mem or "").isdigit()
                        else host / gb),
        "shm_free_gb": None if shm is None else round(shm / gb, 1),
        "disk_free_gb": round(shutil.disk_usage(work_dir).free / gb),
        "nvidia_smi": _nvidia_smi("name,memory.total,driver_version"),
    }

    def save():
        with open(os.path.join(work_dir, "environment.json"), "w") as fh:
            json.dump(info, fh, indent=2)

    save()  # keep what is known even if an import below fails
    import cv2
    import numpy
    import torch

    info.update(torch=torch.__version__, torch_cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), numpy=numpy.__version__,
                cv2=cv2.__version__, cuda_available=torch.cuda.is_available())
    if torch.cuda.is_available():
        info.update(gpu=torch.cuda.get_device_name(0),
                    gpu_gb=round(torch.cuda.get_device_properties(0).total_memory / gb, 1))
    save()
    print(json.dumps(info, indent=2))
    if info["cuda_available"]:
        # is_available() is True even when torch has no kernels for this GPU.
        x = torch.randn(1, 4, 32, 32, device="cuda")
        torch.nn.functional.conv2d(x, x[:, :, :3, :3]).sum().item()
    elif require_gpu:
        raise RuntimeError("PyTorch cannot see a GPU. Choose a GPU instance and a "
                           "PyTorch template, then use Run All again.")
    return info


# --- stages -------------------------------------------------------------------

class _Tee:
    """Write to the notebook and to the stage's log file."""

    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, text):
        self.stream.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)

    def flush(self):
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


class Runtime:
    """Run stages in order, skipping the rest after the first failure."""

    def __init__(self, work_dir: str, run_name: str):
        self.work_dir, self.run_name = work_dir, run_name
        self.state_path = os.path.join(work_dir, "stages.json")
        self.log_dir = os.path.join(work_dir, "logs")
        os.makedirs(self.log_dir, exist_ok=True)
        old = _load(self.state_path) or {}
        died = [s["name"] for s in old.get("stages", []) if s["status"] == "running"]
        self.state = {"run_name": run_name, "stages": [], "notes": []}
        if died:
            self.state["notes"].append(
                f"The previous session stopped during {died[0]!r} without an error. "
                "The kernel was restarted or killed (often out of system RAM).")
        self._save()

    def _save(self):
        tmp = self.state_path + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(self.state, fh, indent=2)
        os.replace(tmp, self.state_path)

    def run(self, name: str, fn, *args, **kwargs):
        """Run ``fn`` as a stage. Returns its result, or ``None`` if it failed."""
        # Re-running a single cell replaces that stage and everything after it.
        names = [s["name"] for s in self.state["stages"]]
        if name in names:
            del self.state["stages"][names.index(name):]
        stage = {"name": name, "status": "running", "seconds": 0.0}
        failed = [s["name"] for s in self.state["stages"] if s["status"] != "ok"]
        self.state["stages"].append(stage)
        if failed:
            stage["status"] = "skipped"
            self._save()
            print(f"Skipped {name}: {failed[0]} did not finish. See the last cell.")
            return None

        self._save()
        start, result = time.time(), None
        out, err = sys.stdout, sys.stderr
        with open(os.path.join(self.log_dir, f"{name}.log"), "w") as log:
            sys.stdout, sys.stderr = _Tee(out, log), _Tee(err, log)
            try:
                result = fn(*args, **kwargs)
                stage["status"] = "ok"
            except (Exception, KeyboardInterrupt, SystemExit) as exc:
                stage["status"] = ("interrupted" if isinstance(exc, KeyboardInterrupt)
                                   else "failed")
                stage["error"] = f"{type(exc).__name__}: {exc}"[:1500]
                stage["traceback"] = traceback.format_exc()
                print(stage["traceback"])
            finally:
                sys.stdout, sys.stderr = out, err
        stage["seconds"] = time.time() - start
        self._save()
        print(f"[{name}] {stage['status']} in {stage['seconds']:.0f}s", flush=True)
        return result

    def report(self) -> str:
        text = build_report(self.work_dir, self.run_name)
        with open(os.path.join(self.work_dir, "report.txt"), "w") as fh:
            fh.write(text)
        return text


# --- report -------------------------------------------------------------------

def _load(path: str):
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _tail(text: str, lines: int) -> str:
    return "\n".join(line[-300:] for line in text.splitlines()[-lines:])


def _num(value, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def _best_epoch(epochs) -> dict | None:
    finite = [e for e in epochs if math.isfinite(e["val_epe"])]
    return min(finite, key=lambda e: e["val_epe"], default=None)


def find_warnings(config, epochs, evaluation, stages=()) -> list[str]:
    """Point out likely problems, as leads to check rather than conclusions."""
    out = [f"STAGE {s['status'].upper()}: {s['name']}" for s in stages
           if s["status"] in ("failed", "interrupted", "running")]
    if epochs:
        last, steady = epochs[-1], epochs[1:] or epochs  # epoch 1 includes warm-up
        wait = sum(e["data_wait_frac"] for e in steady) / len(steady)
        util = [e["gpu"]["util"] for e in steady if e.get("gpu")]
        if wait > 0.10:
            out.append(f"DATA BOTTLENECK: {wait:.0%} of training time was spent "
                       "waiting for data")
        if util and sum(util) / len(util) < 85:
            out.append(f"GPU UNDERUSED: {sum(util) / len(util):.0f}% average utilisation")
        bad = sum(e["bad_loss_steps"] for e in epochs)
        if bad:
            out.append(f"NON-FINITE LOSS on {bad} steps")
        bad = sum(e["bad_grad_steps"] for e in epochs)
        if bad > 5 * len(epochs):
            out.append(f"MANY SKIPPED UPDATES: non-finite gradients on {bad} steps")
        best = _best_epoch(epochs)
        if not math.isfinite(last["val_epe"]):
            out.append(f"NON-FINITE VALIDATION at epoch {last['epoch']}")
        elif last["val_epe"] > 1.05 * best["val_epe"]:
            out.append(f"VAL GOT WORSE: {best['val_epe']:.3f} at epoch {best['epoch']}, "
                       f"{last['val_epe']:.3f} at epoch {last['epoch']}")
        if config and last["epoch"] < config["epochs"]:
            out.append(f"INCOMPLETE: {last['epoch']}/{config['epochs']} epochs")
    if evaluation:
        p = evaluation["profile"]
        if evaluation["val_epe"] >= 0.8 * p["zero_flow_epe"]:
            out.append("NOT LEARNING: barely better than predicting zero flow")
        stored = evaluation["stored_val_epe"]
        if abs(evaluation["val_epe"] - stored) > 0.02 * stored:
            out.append(f"CHECKPOINT MISMATCH: scored {evaluation['val_epe']:.4f}, but "
                       f"training recorded {stored:.4f}")
        low = {k: round(v, 2) for k, v in p["pred_over_gt_magnitude"].items()
               if v is not None and v < 0.9 and not k.startswith("0-")}
        if low:
            out.append(f"FLOW TOO SMALL: predicted/true magnitude {low}")
        coarse = p["coarse_epe_by_iter_quarter_res"]
        if coarse and coarse[-1] > 1.1 * min(coarse):
            out.append(f"RECURRENCE DIVERGES: best at iteration "
                       f"{coarse.index(min(coarse)) + 1} of {len(coarse)} "
                       "(expected unless seq_weight > 0)")
        if p["nonfinite_predictions"]:
            out.append(f"NON-FINITE PREDICTIONS: {p['nonfinite_predictions']}")
    return out


def _epoch_table(epochs) -> list[str]:
    rows = ["  ep     lr  tr_loss  tr_epe val_loss val_epe  gnorm gn_max badL badG "
            "amp_scale img/s wait% gpu%  watt memGB  sec"]
    for e in epochs:
        g = e.get("gpu") or {}
        rows.append(
            f"{e['epoch']:4d} {e['lr']:.0e} {e['train_loss']:8.3f} {e['train_epe']:7.3f} "
            f"{e['val_loss']:8.3f} {e['val_epe']:7.3f} {e['grad_norm_mean']:6.2f} "
            f"{e['grad_norm_max']:6.1f} {e['bad_loss_steps']:4d} {e['bad_grad_steps']:4d} "
            f"{e['amp_scale']:9.0f} {e['img_per_s']:5.0f} {e['data_wait_frac'] * 100:5.1f} "
            f"{_num(g.get('util'), 0):>4} {_num(g.get('power_w'), 0):>5} "
            f"{e['peak_mem_gb']:5.1f} {e['train_s'] + e['val_s']:4.0f}")
    return rows


def _fullsize_table(scores: dict, run_name: str) -> list[str]:
    """Rows per model, then the new run against each model's better input size,
    then against each model at the same input size."""
    out = ["native = full-size input; train_scale = squashed to 256x256, then resized "
           "back", "Columns: EPE overall, then by true motion; size = pred/true above "
           "32 px (1.0 is correct)"]
    for name, checkpoints in scores.items():
        for which, r in checkpoints.items():
            for mode, v in r["modes"].items():
                strata = "  ".join(f"{k}px {_num(s['epe'])}"
                                   for k, s in v["stratified"].items() if s["pixels"])
                bad = f"  NON-FINITE: {r['nonfinite']}" if r["nonfinite"] else ""
                at = (f", {r['iterations']} iterations (trained {r['trained_iterations']})"
                      if "trained_iterations" in r else "")
                out.append(f"{name} {which}.pt (epoch {r['epoch']}{at}) {mode}: "
                           f"EPE {v['epe']:.4f}  {strata}  size {_num(v['fast_size'])}{bad}")
    if run_name not in scores:
        return out + [f"{run_name}: not scored yet"]

    def rows(v):
        return {"EPE": v["epe"], **{f"{k}px": s["epe"] for k, s in
                                    v["stratified"].items() if s["pixels"]}}

    new = scores[run_name]["final"]["modes"]["native"]
    for name in (n for n in scores if n != run_name):
        modes = scores[name]["final"]["modes"]
        old = {m: rows(v) for m, v in modes.items()}
        # Each number is compared with the older model's better input size.
        change = "  ".join(f"{k} {value / min(o[k] for o in old.values()) - 1:+.1%}"
                           for k, value in rows(new).items())
        best = min(modes.values(), key=lambda v: v["epe"])["per_image"]
        wins = sum(a < b for a, b in zip(new["per_image"], best))
        out.append(f"{run_name} (native) VS {name} (its better input size for each "
                   f"number), final.pt, negative is better: {change}\n"
                   f"  better on {wins}/{len(best)} images")
    # The line above compares a squashed run's native score with the older model's
    # better size, which is unfair between two squashed models. These compare like
    # with like. Two decimals, so rounding cannot decide a 3% cutoff.
    mine = scores[run_name]["final"]["modes"]
    for name in (n for n in scores if n != run_name):
        theirs = scores[name]["final"]["modes"]
        for mode in (m for m in mine if m in theirs):
            a, b = mine[mode], theirs[mode]
            ref = rows(b)
            change = "  ".join(f"{k} {value / ref[k] - 1:+.2%}"
                               for k, value in rows(a).items() if k in ref)
            wins = sum(x < y for x, y in zip(a["per_image"], b["per_image"]))
            out.append(f"SAME INPUT SIZE, {mode}: {run_name} VS {name}, final.pt, "
                       f"negative is better: {change}; better on "
                       f"{wins}/{len(b['per_image'])} images")
    return out


def build_report(work_dir: str, run_name: str) -> str:
    """Summarise everything on disk. Contains no environment variables or hostnames."""
    run_dir = os.path.join(work_dir, "runs", run_name)
    state = _load(os.path.join(work_dir, "stages.json")) or {"stages": [], "notes": []}
    # Crop and residual runs keep their own speed test, so the shared one is never
    # overwritten.
    tuning = (_load(os.path.join(run_dir, "tuning.json"))
              or _load(os.path.join(work_dir, "tuning.json")))
    config = _load(os.path.join(run_dir, "config.json"))
    epochs = _load(os.path.join(run_dir, "epochs.json")) or []
    evaluation = _load(os.path.join(run_dir, "eval.json"))
    if evaluation and epochs:
        best = _best_epoch(epochs)
        if best is None or evaluation["best_epoch"] != best["epoch"]:
            evaluation = None  # left over from before training continued

    out = [f"===== FLOWWW REPORT START | run {run_name} | code {code_hash()} | "
           f"{time.strftime('%Y-%m-%d %H:%M')} ====="]

    out.append("\n## STAGES")
    out += [f"{s['name']:<12} {s['status']:<12} {s['seconds']:8.0f}s  "
            f"{s.get('error', '').split(chr(10))[0]}"
            for s in state["stages"]]
    out += [f"NOTE: {n}" for n in state["notes"]]

    out.append("\n## POSSIBLE PROBLEMS")
    out += find_warnings(config, epochs, evaluation, state["stages"]) or ["none detected automatically"]

    for s in state["stages"]:
        if s["status"] in ("failed", "interrupted", "running"):
            out += [f"\n## TRACEBACK ({s['name']})", _tail(s.get("traceback", "none"), 60)]
            log = _read(os.path.join(work_dir, "logs", f"{s['name']}.log")) or ""
            if s.get("traceback"):
                log = log.replace(s["traceback"].strip(), "(traceback above)")
            out += [f"\n## LAST LOG LINES ({s['name']})", _tail(log, 30)]

    out.append("\n## ENVIRONMENT")
    out.append(json.dumps(_load(os.path.join(work_dir, "environment.json"))))
    out.append("\n## DATA")
    out.append(json.dumps(_load(os.path.join(work_dir, "data", "data_check.json"))))

    out.append("\n## SPEED TEST")
    if tuning:
        key = tuning["key"]
        size = key.get("crop_size") or [key["resolution"]] * 2
        out.append(f"input {size[0]}x{size[1]} (HxW)")
        for t in tuning["trials"]:
            result = ("out of memory" if t.get("oom") else
                      f"{t['img_per_s']:.0f} img/s, {t['peak_gb']:.1f} GB")
            out.append(f"batch {t['batch_size']:>3} channels_last="
                       f"{t['channels_last']!s:<5} {result}")
        out.append(f"chosen: batch {tuning['chosen']['batch_size']}")
    else:
        out.append("not run")

    out.append("\n## CONFIG")
    out.append(json.dumps(config))

    out.append(f"\n## TRAINING ({len(epochs)} epochs recorded)")
    if (config or {}).get("crop_size"):
        out.append("NOTE: this run's validation EPE and motion groups here and in "
                   "EVALUATION use full-size pixels.\nDo not compare them with "
                   "256x256 runs. Use FULL-SIZE CHAIRS TEST for that.")
    if epochs:
        out += _epoch_table(epochs)
        for label, e in (("best", _best_epoch(epochs)), ("last", epochs[-1])):
            if e is None:
                continue
            strata = "  ".join(f"{k}px {_num(v['epe'])}"
                               for k, v in e["stratified"].items() if v["pixels"])
            out.append(f"{label} (epoch {e['epoch']}) val EPE by true motion: {strata}")

    out.append("\n## EVALUATION (best.pt)")
    if evaluation:
        p = evaluation["profile"]
        out.append(f"epoch {evaluation['best_epoch']}  EPE {evaluation['val_epe']:.4f}  "
                   f"(recorded in training {evaluation['stored_val_epe']:.4f}, "
                   f"zero flow {p['zero_flow_epe']:.4f})")
        for k, v in evaluation["stratified"].items():
            out.append(f"  {k:>6}px: EPE {_num(v['epe'])}  {v['fraction']:6.1%} of pixels"
                       f"  pred/true magnitude {_num(p['pred_over_gt_magnitude'][k])}")
        out.append("EPE by iterations: " + json.dumps(
            {k: round(v, 4) for k, v in evaluation["iter_sweep"].items()}))
        out.append("coarse EPE after each iteration (1/4 res): " + json.dumps(
            [round(v, 3) for v in p["coarse_epe_by_iter_quarter_res"]]))
        out.append("per-image EPE: " + json.dumps(
            {k: round(v, 3) for k, v in p["per_image_epe"].items()}))
        out.append(f"outliers {json.dumps({k: round(v, 4) for k, v in p['outlier_frac'].items()})}"
                   f"  bias (u, v) {[round(b, 4) for b in p['bias_uv']]}")
        out.append("worst validation images [index, EPE]: " + json.dumps(
            [[i, round(v, 2)] for i, v in p["worst_val_images"]]))
    else:
        out.append("not available")

    stages = {s["name"]: s["status"] for s in state["stages"]}
    if "reference" in stages:
        out.append("\n## FULL-SIZE CHAIRS TEST (full-size pixels, full precision)")
        scores = (_load(os.path.join(work_dir, "fullsize.json"))
                  if stages["reference"] == "ok" else None)
        if scores and stages.get("compare") != "ok":
            scores.pop(run_name, None)
        out += _fullsize_table(scores, run_name) if scores else ["not available"]

    end = "\n===== FLOWWW REPORT END ====="
    text = "\n".join(out)
    if len(text) > MAX_REPORT_CHARS:
        # Errors come first and evaluation last, so shorten the middle.
        keep = (MAX_REPORT_CHARS - 100) // 2
        text = text[:keep] + "\n... [middle of report shortened] ...\n" + text[-keep:]
    return text + end
