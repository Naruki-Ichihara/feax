"""Figure for docs/advanced/cahn_hilliard.md: the example's spinodal decomposition, run as
written, with snapshots of the concentration and its free energy and mass over time.

    PYTHONPATH=. python3 docs/figures/cahn_hilliard.py
"""
import faulthandler
import signal
import sys
import tempfile
from pathlib import Path

import numpy as onp

faulthandler.register(signal.SIGUSR1)          # kill -USR1 <pid> dumps the stack
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "examples/advance"))
from docs_plot import use_style, panel_label, clean_colorbar, NPG, npg_cmap  # noqa: E402

import jax
jax.config.update("jax_enable_x64", True)
import feax as fe
from feax.solvers.time_solver import TimeConfig, run
import cahn_hilliard as ch                                       # the example, unchanged

snaps = {}


class Recorded(ch.CahnHilliardPipeline):
    def save(self, state, step, t, output_dir):
        snaps[step] = onp.asarray(self.problem.unflatten_fn_sol_list(state)[0][:, 0])


mesh = fe.mesh.rectangle_mesh(Nx=ch.Nx, Ny=ch.Ny, domain_x=1.0, domain_y=1.0)
cache = HERE / ".cache" / "cahn_hilliard.npz"
cache.parent.mkdir(exist_ok=True)
if cache.exists() and "--replot" in sys.argv:
    z = onp.load(cache)
    snaps = {int(s): c for s, c in zip(z["steps"], z["c"])}
else:
    pipe = Recorded()
    with tempfile.TemporaryDirectory() as out:
        run(pipe, mesh, TimeConfig(dt=ch.dt, t_end=ch.n_steps * ch.dt, save_every=5,
                                   print_every=1), output_dir=out)
    snaps.setdefault(0, onp.asarray(pipe._c0[:, 0]))
    onp.savez(cache, steps=onp.array(sorted(snaps)), c=onp.stack([snaps[k] for k in sorted(snaps)]))
steps = sorted(snaps)
print("snapshots at steps", steps)

# --- free energy and mass on the structured grid ----------------------------------------
x = onp.asarray(mesh.points)
xi, yi = onp.unique(onp.round(x[:, 0], 9)), onp.unique(onp.round(x[:, 1], 9))
idx = onp.lexsort((onp.round(x[:, 1], 9), onp.round(x[:, 0], 9)))
grid = lambda c: c[idx].reshape(len(xi), len(yi))
trap = lambda F: onp.trapezoid(onp.trapezoid(F, yi, axis=1), xi)


def energy(c):
    C = grid(c)
    gx, gy = onp.gradient(C, xi, yi)
    return trap(100 * C ** 2 * (1 - C) ** 2 + 0.5 * ch.lmbda * (gx ** 2 + gy ** 2))


t = onp.array(steps) * ch.dt
Fe = onp.array([energy(snaps[s]) for s in steps])
mass = onp.array([trap(grid(snaps[s])) for s in steps])
print(f"free energy {Fe[0]:.4f} -> {Fe[-1]:.4f}, monotone: {bool(onp.all(onp.diff(Fe) <= 0))}; "
      f"mass drift {onp.abs(mass - mass[0]).max():.1e} (mean c {mass[0]:.4f})")

# --- figure ------------------------------------------------------------------------------
use_style()
show = [0, 10, 25, ch.n_steps]
FW, FH = 7.2, 4.0                      # figure size [in]; axes placed in inches for alignment
fig = plt.figure(figsize=(FW, FH))
def box(x, y, w, h):
    return fig.add_axes([x / FW, y / FH, w / FW, h / FH])
L0, R0, G, W = 0.62, 6.82, 0.2, None
W = (R0 - L0 - 3 * G) / 4              # snapshot width = height
Y0 = 2.45
X, Y = onp.meshgrid(xi, yi, indexing="ij")
cmap = npg_cmap("navy")
axes = []
for k, s in enumerate(show):
    a = box(L0 + k * (W + G), Y0, W, W)
    pc = a.pcolormesh(X, Y, grid(snaps[s]), cmap=cmap, vmin=0, vmax=1, shading="gouraud",
                      rasterized=True)
    a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([])
    for sp in a.spines.values():
        sp.set_visible(False)
    a.set_xlabel(fr"$t = {s * ch.dt * 1e5:.3g} \times 10^{{-5}}$" if s else r"$t = 0$")
    axes.append(a)
cax = box(R0 + 0.1, Y0, 0.08, W)
cb = fig.colorbar(pc, cax=cax)
cb.set_ticks([0, 0.5, 1]); cb.set_label(r"$c$")
clean_colorbar(cb)

BW = (R0 - L0 - 1.0) / 2               # two plots, 1.0 in between for c's axis label
bx = box(L0, 0.45, BW, 1.35)
bx.plot(t * 1e4, Fe, "o-", ms=3, lw=1.0, color=NPG["red"])
bx.set(xlabel=r"$t$ $(\times 10^{-4})$", ylabel="free energy")
cx = box(R0 - BW, 0.45, BW, 1.35)
cx.plot(t * 1e4, (mass - mass[0]) * 1e12, "o-", ms=3, lw=1.0, color=NPG["navy"])
cx.set(xlabel=r"$t$ $(\times 10^{-4})$", ylabel=r"mass change $(\times 10^{-12})$")
panel_label(axes[0], "a", dx=-0.3, dy=1.04)
panel_label(bx, "b", dx=-0.17, dy=1.06)
panel_label(cx, "c", dx=-0.17, dy=1.06)
out = ROOT / "docs/static/img/tutorials/cahn_hilliard.png"
fig.savefig(out, dpi=200, transparent=True, bbox_inches="tight")
print(out)
