"""Zero-shot evaluation on the MPI-Sintel training set.

No model here has trained on Sintel, so this measures generalisation. Use it to
check milestones, not to choose settings: tuning on it would spend the only
fair out-of-domain test there is.

Protocol (fixed before any result was seen):

* The headline is **full-size frames, at the iteration count the model trained
  with**, with every pixel counted, as in RAFT's ``validate_sintel``. All frames
  are the same size, so the pixel mean equals Sintel's mean over frames.
* The other input sizes and iteration counts are diagnostics. Predictions are
  always resized back, so every EPE is in full-size pixels.
* Full precision, not AMP: above 256 px, fp16 can only represent flow in steps
  of 0.25 px.

Sintel is licensed for non-commercial research and must not be redistributed.
"""

from __future__ import annotations

import hashlib
import json
import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import cv2
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from .data import read_flo, to_tensors
from .engine import resolve_device
from .evaluate import load_for_eval
from .ops import normalize_imgs, resize_flow, warp
from .prepare import _extract_some, download
from .runtime import available_cpus, shm_free_bytes

SINTEL_URL = "https://files.is.tue.mpg.de/sintel/MPI-Sintel-complete.zip"
PASSES = ("clean", "final")
# The zip also holds the test set and submission programs, which are not needed.
WANTED = tuple(f"training/{d}/" for d in (*PASSES, "flow", "occlusions"))
MODES = ("native", "train_scale", "square256")
ITERATIONS = (2, 4, 6, 8, 12, 16, 24)
SPEEDS = {"s0-10": (0.0, 10.0), "s10-40": (10.0, 40.0), "s40+": (40.0, float("inf"))}
GROUPS = ("all", "matched", "unmatched", *SPEEDS)


# --- data ---------------------------------------------------------------------

@dataclass(frozen=True)
class Pair:
    scene: str
    frame: int

    def path(self, root: str, kind: str, offset: int = 0) -> str:
        ext = "flo" if kind == "flow" else "png"
        return os.path.join(root, "training", kind, self.scene,
                            f"frame_{self.frame + offset:04d}.{ext}")


def find_pairs(root: str) -> list[Pair]:
    """Every training pair with ground truth; fails if one of its files is missing."""
    flow_dir = os.path.join(root, "training", "flow")
    pairs = [Pair(scene, int(name[len("frame_"):-len(".flo")]))
             for scene in sorted(os.listdir(flow_dir))
             if os.path.isdir(os.path.join(flow_dir, scene))
             for name in sorted(os.listdir(os.path.join(flow_dir, scene)))
             if name.startswith("frame_") and name.endswith(".flo")]
    missing = [path for p in pairs for path in
               [p.path(root, "occlusions"),
                *(p.path(root, kind, k) for kind in PASSES for k in (0, 1))]
               if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} Sintel files missing, e.g. {missing[:3]}")
    return pairs


class SintelDataset(Dataset):
    """``(img1, img2, flow, occluded, index)`` at full size, images in ``[0, 1]``."""

    def __init__(self, root: str, pairs: list[Pair], render: str):
        self.root, self.pairs, self.render = root, pairs, render

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        pair = self.pairs[i]
        images = []
        for offset in (0, 1):
            path = pair.path(self.root, self.render, offset)
            img = cv2.imread(path, cv2.IMREAD_COLOR)
            if img is None:  # never substitute a frame in a benchmark
                raise ValueError(f"unreadable image: {path}")
            images.append(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        path = pair.path(self.root, "occlusions")
        mask = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise ValueError(f"unreadable mask: {path}")
        flow = read_flo(pair.path(self.root, "flow"))
        if not images[0].shape[:2] == images[1].shape[:2] == mask.shape == flow.shape[:2]:
            raise ValueError(f"mismatched sizes in {pair}")
        return (*to_tensors(*images, flow), torch.from_numpy(mask > 0), i)


def check_sintel(root: str, expected: int) -> dict:
    """Check the counts, that frames share one size, and the flow direction."""
    pairs = find_pairs(root)
    if len(pairs) != expected:
        raise RuntimeError(f"found {len(pairs)} Sintel pairs, expected {expected}")
    sizes = {os.path.getsize(p.path(root, "flow")) for p in pairs}
    if len(sizes) != 1:
        raise RuntimeError(f"flow files have different sizes: {sorted(sizes)}")

    # Visible pixels only: occluded ones have no match in the second frame.
    sample = pairs[:: max(1, len(pairs) // 16)]
    errors = {}
    for render in PASSES:
        total = {"warped": 0.0, "unwarped": 0.0, "wrong_direction": 0.0}
        data = SintelDataset(root, sample, render)
        for i in range(len(sample)):
            img1, img2, flow, occluded, _ = data[i]
            for key, f in (("warped", flow), ("unwarped", flow * 0),
                           ("wrong_direction", -flow)):
                diff = (warp(img2[None], f[None])[0] - img1).abs().mean(0)
                total[key] += diff[~occluded].mean().item() / len(sample)
        errors[render] = total
        if total["warped"] >= min(total["unwarped"], total["wrong_direction"]):
            raise RuntimeError(f"Sintel {render}: flow does not align the frames: {total}")
    result = {"pairs": len(pairs), "scenes": len({p.scene for p in pairs}),
              "frame_size_hw": list(flow.shape[-2:]), "warp_error_visible": errors}
    print(json.dumps(result))
    return result


def prepare_sintel(data_dir: str, url: str = SINTEL_URL, expected: int = 1041,
                   unzipped_bytes: int = 7_000_000_000) -> dict:
    """Download, unzip and check Sintel. Safe to repeat."""
    os.makedirs(data_dir, exist_ok=True)
    marker = os.path.join(data_dir, "unzipped.ok")
    if not os.path.exists(marker):
        zip_path = os.path.join(data_dir, "MPI-Sintel-complete.zip")
        download(url, zip_path, connections=4, reserve_bytes=unzipped_bytes)
        with zipfile.ZipFile(zip_path) as zf:
            names = [i.filename for i in zf.infolist()
                     if i.filename.startswith(WANTED) and not i.is_dir()]
        if not names or any(".." in name.split("/") for name in names):
            raise ValueError("the zip does not look like MPI-Sintel-complete.zip")
        print(f"Unzipping {len(names):,} files", flush=True)
        groups = [names[i : i + 200] for i in range(0, len(names), 200)]
        with ProcessPoolExecutor(min(available_cpus(), 16)) as pool:
            for future in [pool.submit(_extract_some, zip_path, data_dir, g)
                           for g in groups]:
                future.result()  # re-raises, including a failed CRC check
        with open(marker, "w"):
            pass
    result = {"root": data_dir, **check_sintel(data_dir, expected)}
    with open(os.path.join(data_dir, "data_check.json"), "w") as fh:
        json.dump(result, fh)
    return result


# --- prediction ---------------------------------------------------------------

def input_size(mode: str, h: int, w: int) -> tuple[int, int]:
    """Model input size ``(H, W)``; both must be divisible by 4.

    ``native``       full size, the standard protocol.
    ``train_scale``  shrinks each axis as training shrank 512x384 Chairs frames
                     to 256x256, so shapes and motion are distorted the same way.
    ``square256``    exactly the training input size, but squashed far more.
    """
    def fit(x: float) -> int:
        return max(4, round(x / 4) * 4)

    if mode == "native":
        return fit(h), fit(w)
    if mode == "train_scale":
        return fit(h * 256 / 384), fit(w * 256 / 512)
    if mode == "square256":
        return 256, 256
    raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")


def flows_by_iteration(model, img1, img2, iterations):
    """Predict once and return the flow after each requested iteration count.

    The hidden state after ``k`` iterations does not depend on how many follow,
    so one long pass gives every answer. Returns ``({k: flow}, coarse_flows)``.
    """
    hidden, skips = [], []
    hooks = [
        model.gru.register_forward_hook(lambda m, i, out: hidden.append(out)),
        # The first encoder call is img1's, whose skips the decoder uses.
        model.encoder.register_forward_hook(lambda m, i, out: skips.append(out[1:])),
    ]
    try:
        out = model(img1, img2, n_iters=max(iterations), return_coarse=True)
    finally:
        for hook in hooks:
            hook.remove()
    s2, s1 = skips[0]
    # coarse_flows[k - 1] is the running flow after iteration k; a residual model
    # adds it to the decoder's output, so the decoder alone would be wrong.
    flows = {k: out.final if k == max(iterations)
             else model.decode(hidden[k - 1], out.coarse_flows[k - 1], s2, s1)[-1]
             for k in iterations}
    return flows, out.coarse_flows


def predict(model, img1, img2, mode: str, iterations, channels_last: bool = False):
    """Predict at ``mode``'s input size, returned in full-size pixels."""
    h, w = img1.shape[-2:]
    size = input_size(mode, h, w)
    if size != (h, w):
        # Plain bilinear with no antialiasing, like the training loader's cv2.resize.
        img1, img2 = (F.interpolate(x, size, mode="bilinear", align_corners=False)
                      for x in (img1, img2))
    fmt = torch.channels_last if channels_last else torch.contiguous_format
    img1, img2 = (normalize_imgs(x).contiguous(memory_format=fmt) for x in (img1, img2))
    flows, coarse = flows_by_iteration(model, img1, img2, iterations)
    if size != (h, w):
        flows = {k: resize_flow(f, h, w) for k, f in flows.items()}
    return flows, coarse


# --- scoring ------------------------------------------------------------------

class Tally:
    """Per-pixel sums for one render pass and input size."""

    def __init__(self, device, main: int, iterations):
        zeros = lambda *n: torch.zeros(*n, dtype=torch.float64, device=device)  # noqa: E731
        self.main = main                           # the headline iteration count
        self.groups = zeros(len(GROUPS), 4)        # error, pixels, |pred|, |gt|
        self.outliers = zeros(3)                   # errors over 1, 3 and 5 px
        self.sweep = {k: zeros(1) for k in iterations}
        self.nonfinite = zeros(1)
        self.coarse: list = []                     # error in quarter-size pixels
        self.coarse_pixels = 0
        self.scenes: dict[str, list[float]] = {}

    def add(self, flows, coarse, gt, occluded, scenes) -> None:
        pred = flows[self.main]
        err = (pred - gt).norm(dim=1).double()
        pred_mag, gt_mag = pred.norm(dim=1).double(), gt.norm(dim=1).double()
        masks = [torch.ones_like(occluded), ~occluded, occluded,
                 *((gt_mag >= lo) & (gt_mag < hi) for lo, hi in SPEEDS.values())]
        values = torch.stack([err, torch.ones_like(err), pred_mag, gt_mag])
        for row, mask in enumerate(masks):
            self.groups[row] += (values * mask).sum(dim=(1, 2, 3))
        self.outliers += torch.stack([(err > px).sum() for px in (1, 3, 5)])
        for k, flow in flows.items():
            self.sweep[k] += (flow - gt).norm(dim=1).double().sum()
            self.nonfinite += (~torch.isfinite(flow)).sum()

        gt_coarse = resize_flow(gt, *coarse[0].shape[-2:])
        per_iter = torch.stack([(c - gt_coarse).norm(dim=1).double().sum() for c in coarse])
        self.coarse.append(per_iter)
        self.coarse_pixels += gt_coarse[:, 0].numel()
        for scene, value in zip(scenes, err.mean(dim=(1, 2)).tolist()):
            total = self.scenes.setdefault(scene, [0.0, 0])
            total[0] += value
            total[1] += 1

    def result(self) -> dict:
        rows = dict(zip(GROUPS, self.groups.tolist()))
        pixels = rows["all"][1]
        coarse = (torch.stack(self.coarse).sum(0) / self.coarse_pixels).tolist()
        return {
            "epe": {g: (e / n if n else None) for g, (e, n, _, _) in rows.items()},
            "pixel_fraction": {g: n / pixels for g, (_, n, _, _) in rows.items()},
            "zero_flow_epe": {g: (m / n if n else None) for g, (_, n, _, m) in rows.items()},
            "pred_over_gt_magnitude": {g: (p / m if m else None)
                                       for g, (_, _, p, m) in rows.items()},
            "outlier_frac": {f">{px}px": v / pixels
                             for px, v in zip((1, 3, 5), self.outliers.tolist())},
            "iter_sweep": {str(k): v.item() / pixels for k, v in self.sweep.items()},
            "coarse_epe_by_iter": coarse,
            "scene_epe": {s: t / n for s, (t, n) in sorted(self.scenes.items())},
            "nonfinite_values": int(self.nonfinite.item()),
        }


def find_checkpoint(path: str) -> str:
    """Accept a checkpoint file or a run folder, but never an unfinished run."""
    if os.path.isdir(path):
        path = os.path.join(path, "best.pt")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no checkpoint at {path}")
    folder = os.path.dirname(os.path.abspath(path))
    if (os.path.exists(os.path.join(folder, "last.pt"))
            and not os.path.exists(os.path.join(folder, "final.pt"))):
        raise RuntimeError(f"{folder} has not finished training. Wait for it, then "
                           "use Run All again.")
    return path


def _loader(root, pairs, render, batch_size, workers) -> DataLoader:
    if workers is None:
        workers = min(max(available_cpus() - 2, 0), 16)
        shm = shm_free_bytes()
        if shm is not None:  # 8 float channels plus a 1-byte mask, three batches each
            batch_bytes = batch_size * 33 * 436 * 1024
            workers = min(workers, int(0.5 * shm / (3 * batch_bytes)))
    return DataLoader(SintelDataset(root, pairs, render), batch_size=batch_size,
                      num_workers=workers, pin_memory=torch.cuda.is_available())


@torch.inference_mode()
def evaluate_sintel(name: str, checkpoint: str, root: str, out_dir: str,
                    modes=MODES, iterations=ITERATIONS, batch_size: int = 4,
                    workers: int | None = None, device: str = "auto",
                    main_iterations: int | None = None) -> dict:
    """Score one checkpoint and write ``out_dir/<name>.json``.

    The headline uses the trained iteration count unless ``main_iterations`` is
    given; an override is recorded as ``trained_iterations``.
    """
    path = find_checkpoint(checkpoint)
    dev = resolve_device(device)
    with open(path, "rb") as fh:
        digest = hashlib.sha256(fh.read()).hexdigest()[:12]
    meta = torch.load(path, map_location="cpu", weights_only=False)
    config = meta.get("config") or {}
    model, arch, _ = load_for_eval(path, dev)
    channels_last = bool(config.get("channels_last"))
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    main = main_iterations or arch["n_iters"]
    iterations = tuple(sorted({*iterations, main}))
    pairs = find_pairs(root)
    print(f"{name}: {path} (epoch {meta.get('epoch')}, Chairs val EPE "
          f"{meta.get('val_epe')}), {main} iterations", flush=True)

    result = {"name": name, "checkpoint_sha256": digest, "epoch": meta.get("epoch"),
              "chairs_val_epe": meta.get("val_epe"), "arch": arch,
              "seq_weight": config.get("seq_weight"), "pairs": len(pairs),
              "main_iterations": main, "input_hw": {}, "results": {}}
    if main_iterations is not None:
        result["trained_iterations"] = arch["n_iters"]
    for render in PASSES:
        tallies = {m: Tally(dev, main, iterations) for m in modes}
        for img1, img2, gt, occluded, index in _loader(root, pairs, render,
                                                       batch_size, workers):
            img1, img2, gt, occluded = (t.to(dev, non_blocking=True)
                                        for t in (img1, img2, gt, occluded))
            scenes = [pairs[i].scene for i in index.tolist()]
            for mode, tally in tallies.items():
                result["input_hw"][mode] = input_size(mode, *gt.shape[-2:])
                flows, coarse = predict(model, img1, img2, mode, iterations, channels_last)
                tally.add(flows, coarse, gt, occluded, scenes)
        result["results"][render] = {m: t.result() for m, t in tallies.items()}
        for mode in modes:
            r = result["results"][render][mode]
            print(f"  {render:5} {mode:11} EPE {r['epe']['all']:.3f} "
                  f"(zero flow {r['zero_flow_epe']['all']:.3f})", flush=True)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{name}.json")
    with open(out_path + ".tmp", "w") as fh:
        json.dump(result, fh, indent=2)
    os.replace(out_path + ".tmp", out_path)
    return result
