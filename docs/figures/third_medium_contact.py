"""Figure for docs/advanced/third_medium_contact.md: examples/advance/third_medium_contact.py
run unchanged (its VTK writer switched off), then the closed C-shape and the gap between
the two arms as the corner is pushed down.

    PYTHONPATH=. python3 docs/figures/third_medium_contact.py
"""
import re
import runpy
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from docs_plot import use_style, panel_label, NPG  # noqa: E402

import jax
jax.config.update("jax_enable_x64", True)
import feax as fe

frames = {}


def record(mesh, sol_file, point_infos=None, **_):              # replaces the VTK writer
    step = int(re.search(r"step_(\d+)_", sol_file).group(1))
    frames[step] = onp.asarray(dict(point_infos)["displacement"])[:, :2]


fe.utils.save_sol = record
g = runpy.run_path(str(ROOT / "examples/advance/third_medium_contact.py"), run_name="__main__")
pts, cells = g["points_np"], g["cells_np"]
medium = g["is_medium_np"] > 0.5
L, H, t, max_disp, n_steps = g["L"], g["H"], g["t"], g["max_disp"], g["num_steps"]
steps = sorted(frames)
print(f"{len(steps)} converged steps of {n_steps}")

# gap between the arms: nodes on the inner faces y = t (lower arm) and y = H - t (upper),
# for t <= x <= L; the gap at each x is the vertical distance between the deformed faces
low = onp.isclose(pts[:, 1], t) & (pts[:, 0] >= t - 1e-9) & (pts[:, 0] <= L + 1e-9)
up = onp.isclose(pts[:, 1], H - t) & (pts[:, 0] >= t - 1e-9) & (pts[:, 0] <= L + 1e-9)
ol, ou = onp.argsort(pts[low, 0]), onp.argsort(pts[up, 0])


def gaps(u):
    yl = (pts[low] + u[low])[ol]
    yu = (pts[up] + u[up])[ou]
    xs = onp.linspace(t + 0.05, L, 60)
    return onp.interp(xs, yu[:, 0], yu[:, 1]) - onp.interp(xs, yl[:, 0], yl[:, 1])


disp = onp.array([abs(max_disp) * s / n_steps for s in steps])
gmin = onp.array([gaps(frames[s]).min() for s in steps])
print("min gap per step:", onp.round(gmin, 4))

# --- figure ------------------------------------------------------------------------------
use_style()
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.25, 1]})
corner = cells[:, :4]
u_last = frames[steps[-1]]
for k, (s, alpha) in enumerate([(0, 1.0), (steps[-1], 1.0)]):
    if s == 0:
        P = pts[corner]
        ax.add_collection(PolyCollection(P[~medium], facecolor="none", edgecolor="0.75",
                                         lw=0.4))
        continue
    P = (pts + frames[s])[corner]
    ax.add_collection(PolyCollection(P[medium], facecolor="none", edgecolor=NPG["cyan"],
                                     lw=0.3, alpha=0.7))
    ax.add_collection(PolyCollection(P[~medium], facecolor=NPG["navy"], edgecolor="w",
                                     lw=0.3))
ax.plot([0, 0], [-0.03, H + 0.03], color="0.2", lw=1.6)
k_tip = int(onp.where(onp.isclose(pts[:, 0], L) & onp.isclose(pts[:, 1], H))[0][0])
tip = pts[k_tip] + u_last[k_tip]
ax.annotate("", xy=tip, xytext=(tip[0], H + 0.12),
            arrowprops=dict(arrowstyle="-|>", color=NPG["red"], lw=1.2))
ax.plot(*pts[k_tip], "o", ms=3.5, color=NPG["red"])
ax.set_aspect("equal")
ax.set(xlim=(-0.05, 1.15), ylim=(-0.08, H + 0.15), xlabel=r"$x$", ylabel=r"$y$")
bx.plot(onp.r_[0, disp], onp.r_[H - 2 * t, gmin], "o-", ms=3.5, lw=1.0, color=NPG["red"])
bx.axhline(0, color="0.6", lw=0.8, ls="--")
bx.set(xlabel=r"prescribed displacement $|\bar v|$ at $(L, H)$",
       ylabel="smallest gap between the arms", xlim=(0, abs(max_disp)), ylim=(-0.01, None))
panel_label(ax, "a", dx=-0.1)
panel_label(bx, "b", dx=-0.25)
fig.tight_layout()
out = ROOT / "docs/static/img/tutorials/third_medium_contact.png"
fig.savefig(out, dpi=200, transparent=True)
print(out)
