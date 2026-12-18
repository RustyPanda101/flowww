"""Compare models on full-size FlyingChairs validation frames.

Runs trained on squashed frames record EPE in squashed pixels, which cannot be
compared with runs trained on crops. Here every model sees the same 512x384
frames and every EPE is in full-size pixels over every pixel.

* Both input sizes are scored: ``native`` feeds full-size frames, and
  ``train_scale`` squashes them to 256x256, as older runs trained, and resizes
  the flow back. A squashed-run model is judged on whichever suits it better.
* ``final.pt`` decides. ``best.pt`` was picked on these same images, and not at
  the same size for every model, so it is only reported.
* Full precision and the trained iteration count, as in the Sintel test.
* ``zoom=2`` enlarges the frames and doubles the flow (v0.9): a large-motion
  test that is not Sintel, so it may decide between models. Its EPE is in
  enlarged pixels, so it is never mixed with the other modes.
"""

from __future__ import annotations

import json
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import FlyingChairsDataset, discover_triplets, split_triplets
from .engine import resolve_device
from .evaluate import load_for_eval
from .metrics import DEFAULT_BINS, EPEAccumulator
from .ops import resize_flow
from .sintel import find_checkpoint, predict

MODES = ("native", "train_scale")
CHECKPOINTS = ("final", "best")


def zoom_batch(img1, img2, gt, zoom: int):
    """Enlarge both frames ``zoom`` times (bilinear) and the flow to match."""
    if zoom == 1:
        return img1, img2, gt
    h, w = gt.shape[-2:]
    size = (h * zoom, w * zoom)
    img1, img2 = (F.interpolate(x, size, mode="bilinear", align_corners=False)
                  for x in (img1, img2))
    return img1, img2, resize_flow(gt, *size)


@torch.inference_mode()
def score(checkpoint: str, loader, device, iterations: int | None = None,
          modes=MODES, zoom: int = 1) -> dict:
    """Score one checkpoint at every input size, in full-size pixels.

    ``iterations`` overrides the trained count (None keeps it, as every adoption
    test did); an override is recorded as ``trained_iterations`` beside it.
    ``zoom`` enlarges every pair first (see the module docstring).
    """
    path = find_checkpoint(checkpoint)
    meta = torch.load(path, map_location="cpu", weights_only=False)
    channels_last = bool((meta.get("config") or {}).get("channels_last"))
    model, arch, _ = load_for_eval(path, device)
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    iters = iterations or arch["n_iters"]

    accs = {m: EPEAccumulator() for m in modes}
    fast = {m: [0.0, 0.0] for m in modes}          # |pred| and |gt| in the top bin
    per_image: dict[str, list[float]] = {m: [] for m in modes}
    nonfinite = 0
    for batch in loader:
        img1, img2, gt = zoom_batch(*(t.to(device, non_blocking=True) for t in batch),
                                    zoom)
        gt_mag = gt.norm(dim=1)
        top = gt_mag >= DEFAULT_BINS[-1]
        for mode in modes:
            flow = predict(model, img1, img2, mode, (iters,), channels_last)[0][iters]
            nonfinite += int((~torch.isfinite(flow)).sum())
            accs[mode].update(flow, gt)
            fast[mode][0] += flow.norm(dim=1)[top].sum().item()
            fast[mode][1] += gt_mag[top].sum().item()
            per_image[mode] += (flow - gt).norm(dim=1).mean(dim=(1, 2)).tolist()
    result = {"epoch": meta.get("epoch"), "iterations": iters, "nonfinite": nonfinite,
              "modes": {m: {"epe": accs[m].epe, "stratified": accs[m].stratified(),
                            "fast_size": fast[m][0] / fast[m][1] if fast[m][1] else None,
                            "per_image": per_image[m]} for m in modes}}
    if zoom != 1:
        result["zoom"] = zoom
    if iterations is not None:
        result["trained_iterations"] = arch["n_iters"]
    return result


def score_runs(runs: dict[str, str], data: dict, out_path: str, keep: bool = False,
               batch_size: int = 16, workers: int = 8, device: str = "auto",
               iterations: dict[str, int] | None = None) -> dict:
    """Score each ``{name: run folder}`` and save the results to ``out_path``.

    ``keep`` adds to the results already there instead of replacing them.
    ``iterations`` maps a run name to an inference count other than its trained one.
    """
    results = {}
    if keep:
        with open(out_path) as fh:
            results = json.load(fh)
    elif os.path.exists(out_path):
        os.remove(out_path)        # never report an earlier session's numbers
    for name, folder in runs.items():
        for which in CHECKPOINTS:  # check every file before scoring any of them
            find_checkpoint(os.path.join(folder, f"{which}.pt"))

    dev = resolve_device(device)
    triplets = discover_triplets(data["data_root"], verbose=False)
    _, val = split_triplets(triplets, split_file=data["split_file"])
    loader = DataLoader(FlyingChairsDataset(val, None, None), batch_size=batch_size,
                        num_workers=workers, pin_memory=dev.type == "cuda")
    for name, folder in runs.items():
        results[name] = {}
        for which in CHECKPOINTS:
            r = score(os.path.join(folder, f"{which}.pt"), loader, dev,
                      (iterations or {}).get(name))
            results[name][which] = r
            print(f"{name} {which}.pt (epoch {r['epoch']}): " + ", ".join(
                f"{m} EPE {v['epe']:.4f}" for m, v in r["modes"].items()), flush=True)

    if dev.type == "cuda":
        torch.cuda.empty_cache()   # so the speed test measures only its own memory
    with open(out_path + ".tmp", "w") as fh:
        json.dump(results, fh)
    os.replace(out_path + ".tmp", out_path)
    return results
