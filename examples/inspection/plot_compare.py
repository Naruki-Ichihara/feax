"""Stress-strain paths of two runs of periodic_compression_nonlinear.py in one figure.

    python examples/inspection/plot_compare.py mesh_nonlinear.csv mesh_free_nonlinear.csv

The first file is drawn as "periodic sides", the second as "free sides". The points
are joined in step order, so a snap-back shows as the path turning back in strain.
Writes ``compare_periodic_free.png`` next to the first file (``--out`` to change).
"""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SERIES = (("periodic sides", "#2a78d6"), ("free sides", "#eb6834"))
INK, MUTED, GRID = "#1a1a19", "#5f5e58", "#e6e5df"


def load(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    return [100.0 * float(r["strain"]) for r in rows], [float(r["stress_MPa"]) for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("periodic", type=Path)
    parser.add_argument("free", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    out = args.out or args.periodic.with_name("compare_periodic_free.png")

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "mathtext.fontset": "cm"})
    fig, ax = plt.subplots(figsize=(8.0, 5.6), dpi=200)
    fig.patch.set_facecolor("white")
    peaks = []
    for (label, color), path in zip(SERIES, (args.periodic, args.free)):
        strain, stress = load(path)
        ax.plot(strain, stress, color=color, lw=2.0, marker="o", ms=3.2, mec="white", mew=0.6,
                label=label, zorder=3)
        i = max(range(len(stress)), key=stress.__getitem__)
        peaks.append((label, color, strain[i], stress[i]))
        ax.plot([strain[i]], [stress[i]], marker="o", ms=8, color=color, mec="white", mew=2.0, zorder=4)

    # one direct label per path, at its peak: the value that the comparison is about
    for label, color, x, y in peaks:
        ax.annotate(f"{label}\npeak {y:,.0f} MPa at {x:.2f} %", xy=(x, y), xytext=(-14, 6),
                    textcoords="offset points", ha="right", va="bottom", fontsize=12, color=INK)

    ax.set_xlabel("applied compressive strain  [%]", color="black", labelpad=8)
    ax.set_ylabel("nominal compressive stress  [MPa]", color="black", labelpad=8)
    ax.set_xlim(left=0.0)
    ax.set_ylim(bottom=0.0, top=1.15 * max(p[3] for p in peaks))
    ax.grid(True, color=GRID, lw=0.8, zorder=0)
    ax.tick_params(direction="in", length=5, width=0.9, top=True, right=True, colors=INK)
    for spine in ax.spines.values():        # closed frame
        spine.set_color(INK)
        spine.set_linewidth(0.9)
    ax.legend(loc="lower right", frameon=False, labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
