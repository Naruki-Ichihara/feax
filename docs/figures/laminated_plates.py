"""Figure for docs/advanced/laminated_plates.md: the ±45° laminate of
examples/basic/laminate_thermal_warping.py cooled in 10 load steps (von Kármán), against the
same plate with linear strains.

    PYTHONPATH=. python3 docs/figures/laminated_plates.py
"""
import math
import sys
import tempfile
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "examples/basic"))
from docs_plot import use_style, panel_label, clean_colorbar, NPG, npg_diverging  # noqa: E402

import jax
jax.config.update("jax_enable_x64", True)
import feax as fe
from feax.solvers.time_solver import TimeConfig, run
import laminate_thermal_warping as ex                            # the example

N_STEPS = 10
mesh = fe.mesh.rectangle_mesh(Nx=ex.N_X, Ny=ex.N_Y, domain_x=ex.L_X, domain_y=ex.L_Y)
pts = onp.asarray(mesh.points)
tip = onp.isclose(pts[:, 0], ex.L_X, atol=1e-6 * ex.L_X)


def tip_twist(uvw):
    y, w = pts[tip, 1], uvw[tip, 2]
    return math.degrees(math.atan(onp.polyfit(y, w, 1)[0]))


def solve(strains):
    record = {}
    Plate = ex.RampedThermalPlate

    class Chosen(Plate):
        def custom_init(self, *args):
            super().custom_init(*args[:6], nonlinear=strains)

    class Recorded(ex.ThermalRampPipeline):
        def save(self, state, step, t, output_dir):
            record[step] = onp.asarray(self.problem.unflatten_fn_sol_list(state)[0])

    ex.RampedThermalPlate = Chosen
    try:
        with tempfile.TemporaryDirectory() as out:
            run(Recorded(), mesh, TimeConfig(dt=1.0 / N_STEPS, t_end=1.0, save_every=1,
                                             print_every=5), output_dir=out)
    finally:
        ex.RampedThermalPlate = Plate
    steps = sorted(s for s in record if s > 0)
    return onp.array(steps) / N_STEPS, [record[s] for s in steps]


lam, U_vk = solve("von_karman")
lam_l, U_lin = solve("linear")
tw_vk = onp.array([tip_twist(u) for u in U_vk])
tw_lin = onp.array([tip_twist(u) for u in U_lin])
print("load fraction:", lam)
print("tip twist von Karman (deg):", onp.round(tw_vk, 2))
print("tip twist linear     (deg):", onp.round(tw_lin, 2))

# --- figure ------------------------------------------------------------------------------
use_style()
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.3, 1]})
xi, yi = onp.unique(onp.round(pts[:, 0], 12)), onp.unique(onp.round(pts[:, 1], 12))
idx = onp.lexsort((onp.round(pts[:, 1], 12), onp.round(pts[:, 0], 12)))
W = U_vk[-1][idx, 2].reshape(len(xi), len(yi)) * 1e3
X, Y = onp.meshgrid(xi * 1e3, yi * 1e3, indexing="ij")
lim = onp.abs(W).max()
pc = ax.pcolormesh(X, Y, W, cmap=npg_diverging(), vmin=-lim, vmax=lim, shading="gouraud",
                   rasterized=True)
ax.contour(X, Y, W, levels=onp.linspace(-lim, lim, 13)[1:-1], colors="w", linewidths=0.4)
ax.plot([0, 0], [-3, ex.L_Y * 1e3 + 3], color="0.2", lw=1.6)
ax.set_aspect("equal")
ax.set(xlabel=r"$x$ (mm)", ylabel=r"$y$ (mm)", xlim=(-3, ex.L_X * 1e3 + 1))
cb = fig.colorbar(pc, ax=ax, fraction=0.03, pad=0.03)
cb.set_label(r"$w$ (mm)")
clean_colorbar(cb)

bx.plot(onp.r_[0, lam_l], onp.r_[0, onp.abs(tw_lin)], color="0.2", lw=1.0, label="linear strains")
bx.plot(onp.r_[0, lam], onp.r_[0, onp.abs(tw_vk)], "o-", ms=3.5, lw=1.0, color=NPG["red"],
        label="von Kármán")
bx.set(xlabel=r"load fraction $\lambda$ ($\Delta T = \lambda \cdot 150$ K cooling)",
       ylabel="tip twist (deg)", xlim=(0, 1), ylim=(0, None))
bx.legend(frameon=False, loc="upper left")
panel_label(ax, "a", dx=-0.12)
panel_label(bx, "b", dx=-0.25)
fig.tight_layout()
out = ROOT / "docs/static/img/tutorials/laminated_plates.png"
fig.savefig(out, dpi=200, transparent=True)
print(out)
