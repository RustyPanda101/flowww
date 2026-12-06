"""Evaluation metrics.

The stratified EPE is the diagnostic that distinguishes "generally imprecise"
from "fails on large displacements" — the two hypotheses that the sequence loss
and the correlation pyramid respectively address.
"""

from __future__ import annotations

import torch

# Upper edges in pixels; the final bin is unbounded.
DEFAULT_BINS = (4.0, 8.0, 16.0, 32.0)


def bin_labels(bins=DEFAULT_BINS) -> list[str]:
    labels = [f"0-{bins[0]:g}"]
    labels += [f"{lo:g}-{hi:g}" for lo, hi in zip(bins, bins[1:])]
    labels.append(f">{bins[-1]:g}")
    return labels


class EPEAccumulator:
    """Accumulates per-pixel EPE globally and stratified by GT flow magnitude.

    Aggregates over **pixels**, not batches, so a short final batch cannot skew
    the mean — a bias present in the baseline's per-batch ``np.mean``.
    """

    def __init__(self, bins=DEFAULT_BINS):
        self.bins = tuple(bins)
        self.total = 0.0
        self.count = 0
        self.strata_total = [0.0] * (len(self.bins) + 1)
        self.strata_count = [0] * (len(self.bins) + 1)

    @torch.no_grad()
    def update(self, pred: torch.Tensor, gt: torch.Tensor) -> None:
        """Args: ``pred``/``gt`` are ``[B, 2, H, W]`` at the same resolution."""
        err = torch.sqrt(((pred - gt) ** 2).sum(dim=1) + 1e-6).flatten()
        mag = torch.sqrt((gt**2).sum(dim=1) + 1e-6).flatten()
        self.total += err.sum().item()
        self.count += err.numel()

        edges = [0.0, *self.bins, float("inf")]
        for i in range(len(edges) - 1):
            sel = (mag >= edges[i]) & (mag < edges[i + 1])
            if sel.any():
                self.strata_total[i] += err[sel].sum().item()
                self.strata_count[i] += int(sel.sum().item())

    @property
    def epe(self) -> float:
        return self.total / max(self.count, 1)

    def stratified(self) -> dict[str, dict[str, float]]:
        """Per-stratum EPE plus each stratum's share of all pixels."""
        out = {}
        for label, tot, cnt in zip(
            bin_labels(self.bins), self.strata_total, self.strata_count
        ):
            out[label] = {
                "epe": tot / cnt if cnt else float("nan"),
                "pixels": cnt,
                "fraction": cnt / max(self.count, 1),
            }
        return out

    def report(self) -> str:
        lines = [f"EPE {self.epe:.4f} px over {self.count:,} pixels"]
        for label, s in self.stratified().items():
            if s["pixels"]:
                lines.append(
                    f"  |flow| {label:>7} px : EPE {s['epe']:7.4f}"
                    f"   ({100 * s['fraction']:5.2f}% of pixels)"
                )
        return "\n".join(lines)
