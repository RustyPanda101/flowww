"""Inference on image pairs and video.

Replaces the logic that previously lived inside ``inference_test.ipynb``,
including its duplicated copy of the model. The notebook is now a thin driver.

Warp direction is fixed here to match the training loss: flow maps frame1 to
frame2, so ``warp(frame2, flow)`` reconstructs frame1. The old notebook warped
frame1 and compared it to frame2, which was the opposite convention.
"""

from __future__ import annotations

import numpy as np
import torch

from .ops import normalize_imgs, warp


def preprocess_frame(frame_bgr: np.ndarray, resolution=256,
                     device=None) -> torch.Tensor:
    """BGR HWC uint8 frame -> ``[1, 3, H, W]`` tensor in ``[0, 1]``.

    ``resolution`` is an int for a square (how squashed runs trained; aspect ratio
    is not preserved), an ``(H, W)`` pair, or None to keep the frame's own size
    (how crop-trained runs such as C1 and C2 see full-size frames).
    """
    import cv2

    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if resolution is None:
        resized = rgb
    else:
        h, w = ((resolution, resolution) if isinstance(resolution, int)
                else tuple(resolution))
        resized = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_LINEAR)
    t = torch.from_numpy(resized).permute(2, 0, 1).float().unsqueeze(0) / 255.0
    return t.to(device) if device is not None else t


def frame_size(checkpoint: str, h: int, w: int, max_width: int | None = 1024):
    """The ``resolution`` to give ``preprocess_frame`` for this checkpoint.

    Squashed runs (E5, R1, older) trained on a square, so they get their stored
    square size, as before. Crop-trained runs (C1, C2) trained on full-scale frames,
    so they keep the video's aspect ratio: full size, or scaled down to ``max_width``
    if wider. Sizes are rounded down to a multiple of 8, so never above ``max_width``.
    """
    meta = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = meta.get("config") or {}
    if not cfg.get("crop_size"):
        return cfg.get("resolution") or cfg.get("RESOLUTION") or 256
    scale = min(1.0, max_width / w) if max_width else 1.0
    return (max(8, int(h * scale) // 8 * 8), max(8, int(w * scale) // 8 * 8))


@torch.no_grad()
def predict_flow(model, frame1: torch.Tensor, frame2: torch.Tensor,
                 n_iters: int | None = None) -> torch.Tensor:
    """Full-resolution flow for one pair of ``[0, 1]`` tensors. Returns ``[B,2,H,W]``."""
    out = model(normalize_imgs(frame1), normalize_imgs(frame2), n_iters=n_iters)
    return out.final


@torch.no_grad()
def reconstruction_error(frame1: torch.Tensor, frame2: torch.Tensor,
                         flow: torch.Tensor):
    """Warp frame2 back onto frame1 and return ``(reconstruction, per-pixel L2)``.

    Consistent with ``losses.photometric_loss``: it is *frame2* that is warped.
    """
    recon = warp(frame2, flow)
    err = torch.sqrt(((recon - frame1) ** 2).sum(dim=1) + 1e-12)
    return recon, err


def read_video(path: str):
    """Read all frames of a video as BGR arrays. Returns ``(frames, fps)``."""
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames, fps


@torch.no_grad()
def flow_over_frames(model, frames, resolution=256, device=None, n_iters=None,
                     progress=True):
    """Estimate flow for every consecutive frame pair.

    Yields dicts so callers can stream rather than hold the whole video in
    memory, which the previous notebook implementation did.
    """
    iterator = range(len(frames) - 1)
    if progress:
        try:
            from tqdm import tqdm
            iterator = tqdm(iterator, desc="inference")
        except ImportError:
            pass

    for i in iterator:
        t1 = preprocess_frame(frames[i], resolution, device)
        t2 = preprocess_frame(frames[i + 1], resolution, device)
        flow = predict_flow(model, t1, t2, n_iters=n_iters)
        recon, err = reconstruction_error(t1, t2, flow)
        yield {
            "index": i,
            "flow": flow[0].cpu(),
            "frame1": t1[0].cpu(),
            "reconstruction": recon[0].cpu(),
            "error": err[0].cpu(),
        }
