"""Figures for the article "FP64 answers at FP32 speed" (GB10, factor_precision="float32").

Article figures use a lighter style than the tutorial figures: no frame, a light horizontal
grid, direct labels instead of legends, rounded bars. FP64 is blue, FP32 orange.

Data: docs/figures/data/gb10_fp32.json, measured on a DGX Spark (GB10, 128 GB unified memory)
by gb10_fp32_bench.py. Writes three transparent PNGs to docs/static/img/articles/ (the card image: gb10_card.py).

    python docs/figures/gb10_fp32.py
"""
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "static/img/articles"
DATA = json.loads((HERE / "data/gb10_fp32.json").read_text())

BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": ["Arial", "Liberation Sans", "DejaVu Sans"], "mathtext.fontset": "custom",
    "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "axes.labelsize": 10,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 9, "ytick.labelsize": 9,
    "xtick.major.size": 0, "ytick.major.size": 0, "xtick.minor.size": 0, "ytick.minor.size": 0,
    "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
    "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "savefig.transparent": True, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.08, "lines.solid_capstyle": "round",
})


def panel(ax, s):
    ax.text(-0.02, 1.06, s, transform=ax.transAxes, fontsize=12, fontweight="bold",
            color=INK, va="bottom", ha="right")


def dot_line(ax, x, y, c):
    ax.plot(x, y, color=c, lw=1.6, zorder=3)
    ax.plot(x, y, "o", ms=5.5, mfc=c, mec="white", mew=1.2, zorder=4)


gemm = DATA["gemm"]
fe = DATA["fe"]
S = {p: sorted([d for d in fe if d["precision"] == p], key=lambda d: d["dof"]) for p in ("float64", "float32")}


# ---- Figure 1: dense matmul throughput, horizontal bars --------------------------------
def fig_flops():
    n = max(d["n"] for d in gemm)
    v = {d["dtype"]: d["tflops"] for d in gemm if d["n"] == n}
    fig, ax = plt.subplots(figsize=(6.0, 1.9))
    rows = [("FP64", v["float64"], BLUE), ("FP32", v["float32"], ORANGE)]
    h = 0.42
    for i, (lab, val, c) in enumerate(rows):
        # rounded at the data end, square at the baseline
        ax.add_patch(FancyBboxPatch((0, i - h / 2), val, h, boxstyle="round,pad=0,rounding_size=0.12",
                                    mutation_aspect=1 / 18, fc=c, ec="none", zorder=3))
        ax.add_patch(plt.Rectangle((0, i - h / 2), min(val, 0.3), h, fc=c, ec="none", zorder=3))
        ax.text(val + 0.35, i, f"{val:.2f} TFLOP/s" if val < 1 else f"{val:.1f} TFLOP/s",
                va="center", color=INK, fontsize=10)
        if lab == "FP32":
            ax.text(val + 0.35, i - 0.3, f"{v['float32'] / v['float64']:.0f}× FP64",
                    va="center", color=INK2, fontsize=9)
    ax.set_yticks([0, 1], [r[0] for r in rows])
    ax.tick_params(axis="y", labelsize=10, labelcolor=INK)
    ax.set_xlim(0, 24); ax.set_ylim(-0.6, 1.6)
    ax.grid(axis="y", visible=False); ax.grid(axis="x", visible=True)
    ax.set_xlabel(f"dense matrix multiply, $n$ = {n}  (TFLOP/s)")
    return fig


# ---- Figure 2: a solve time, b factor size, against model size ---------------------------
def fig_time_memory():
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.0), gridspec_kw=dict(wspace=0.38))
    labels = {"float64": "FP64 factor", "float32": "FP32 factor\n+ FP64 refinement"}
    for p, c in (("float64", BLUE), ("float32", ORANGE)):
        x = [d["dof"] / 1e6 for d in S[p]]
        dot_line(a, x, [d["total_s"] for d in S[p]], c)
        dot_line(b, x, [d["factor_GB"] for d in S[p]], c)
        a.text(x[-1] + 0.06, S[p][-1]["total_s"], labels[p], color=INK, fontsize=9, va="center")
        b.text(x[-1] + 0.06, S[p][-1]["factor_GB"], labels[p].split("\n")[0], color=INK,
               fontsize=9, va="center")
    a.set(xlabel="degrees of freedom (millions)", ylabel="solve time (s)")
    b.set(xlabel="degrees of freedom (millions)", ylabel="factor size (GB)")
    xmax = max(d["dof"] for d in fe) / 1e6
    for ax in (a, b):
        ax.set_xlim(0, xmax * 1.5); ax.set_ylim(0, None)
    panel(a, "a"); panel(b, "b")
    return fig


# ---- Figure 3: residual of the largest FP32 run after each FP64 correction ---------------
def fig_refinement():
    d = S["float32"][-1]
    hh = d["hist"]
    hh = hh[:next(k for k, r in enumerate(hh) if r < 1e-10) + 1]   # the solver stops here (refine_tol)
    f64 = next(e for e in S["float64"] if e["dof"] == d["dof"])["rel_res"]
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    ax.axhline(f64, color=BLUE, lw=1.2, ls=(0, (5, 3)), zorder=2)
    ax.annotate("FP64 direct solve", (0, f64), xytext=(0, 5), textcoords="offset points",
                color=INK, fontsize=9, ha="left", va="bottom")
    ax.plot(range(len(hh)), hh, color=ORANGE, lw=1.5, zorder=3)
    ax.plot([0, len(hh) - 1], [hh[0], hh[-1]], "o", ms=5, mfc=ORANGE, mec="white", mew=1.2, zorder=4)
    ax.annotate("FP32 factor alone", (0, hh[0]), xytext=(8, 3), textcoords="offset points",
                color=INK, fontsize=9, ha="left", va="bottom")
    ax.annotate(f"done after {len(hh) - 1}", (len(hh) - 1, hh[-1]), xytext=(0, -9), textcoords="offset points",
                color=INK2, fontsize=8.5, ha="center", va="top")
    ax.set(yscale="log", xlabel="FP64 correction steps", ylabel="relative error")
    ax.set_yticks([1e-1, 1e-4, 1e-7, 1e-10],
                  [r"$10^{-1}$", r"$10^{-4}$", r"$10^{-7}$", r"$10^{-10}$"])
    ax.set_ylim(1e-11 / 3, 2.0); ax.set_xlim(-0.4, len(hh) + 0.2); ax.minorticks_off()
    return fig


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    for name, make in (("gb10_flops", fig_flops), ("gb10_time_memory", fig_time_memory),
                       ("gb10_refinement", fig_refinement)):
        make().savefig(OUT / f"{name}.png", dpi=220)
        plt.close("all")
    print("wrote", OUT)
