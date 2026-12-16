"""Draw docs/iterations.png from the saved Sintel results.

Run from the repository root: ``python scripts/plot_iterations.py``
"""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "server_results"
INK, QUIET, GRID = "#191919", "#666666", "#e6e6e6"
RUNS = [  # label, colour, line style, result file
    ("S0: baseline", "#9a9a9a", "--", RESULTS / "early/sintel/results/s0_reference.json"),
    ("C1: crops", "#f47230", "-", RESULTS / "2026-12-06/sintel/results/c1_crops.json"),
    ("C2: crops + residual", "#257de0", "-",
     RESULTS / "2026-12-06/sintel/results/c2_residual_crops.json"),
]
CHOSEN = 12  # picked on FlyingChairs validation, see flowww.iters


def main():
    plt.rcParams["font.family"] = ["Inter", "DejaVu Sans"]
    fig, ax = plt.subplots(figsize=(9, 4.6), dpi=160)
    for label, colour, style, path in RUNS:
        sweep = json.loads(path.read_text())["results"]["clean"]["native"]["iter_sweep"]
        steps = sorted(int(n) for n in sweep)
        epe = [sweep[str(n)] for n in steps]
        ax.plot(steps, epe, style, color=colour, lw=2, marker="o", ms=6,
                markeredgecolor="white", markeredgewidth=1.2, label=label)
        ax.annotate(f"{epe[-1]:.2f}  {label}", (steps[-1], epe[-1]), xytext=(10, 0),
                    textcoords="offset points", va="center", color=INK, fontsize=10)
    ax.annotate(f"{sweep[str(CHOSEN)]:.2f} at {CHOSEN}", (CHOSEN, sweep[str(CHOSEN)]),
                xytext=(0, -18), textcoords="offset points", ha="center",
                color=INK, fontsize=10, fontweight="bold")
    ax.set_xticks(steps)
    ax.set_yticks(range(0, 13, 3))
    ax.set_ylim(0, 12.6)
    ax.set_xlabel("Refinement steps at inference (all trained with 6)", color=QUIET)
    ax.set_ylabel("Sintel clean EPE (px)", color=QUIET)
    ax.set_title("Extra steps help C2 but hurt the earlier models", loc="left",
                 color=INK, fontsize=13, fontweight="bold", pad=14)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)
    ax.tick_params(colors=QUIET, length=0)
    for side in ax.spines.values():
        side.set_visible(False)
    fig.subplots_adjust(left=0.08, right=0.76, top=0.88, bottom=0.13)
    out = ROOT / "docs/iterations.png"
    fig.savefig(out, facecolor="white")
    print("wrote", out)


if __name__ == "__main__":
    main()
