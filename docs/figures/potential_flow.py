"""Figure for docs/advanced/potential_flow.md.

    JAX_PLATFORMS=cpu PYTHONPATH=. python3 docs/figures/potential_flow.py
"""
import importlib.util
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.tri import Triangulation

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from docs_plot import use_style, panel_label, clean_colorbar, NPG  # noqa: E402

spec = importlib.util.spec_from_file_location("pf", ROOT / "examples/basic/potential_flow.py")
pf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pf)

use_style()
mesh, problem, phi = pf.solve(64, 16)
x, c = onp.asarray(mesh.points), onp.asarray(mesh.cells)

# each QUAD9 as 8 triangles on its 9 nodes, for a smooth picture
sub = [(0, 4, 8, 7), (4, 1, 5, 8), (8, 5, 2, 6), (7, 8, 6, 3)]
tris = onp.concatenate([onp.concatenate([c[:, [q[0], q[1], q[2]]], c[:, [q[0], q[2], q[3]]]])
                        for q in sub])
# nodal speed: the cell-mean gradient averaged over the cells around each node
cell_grad = onp.asarray(problem.fes[0].sol_to_grad(phi[:, None]))[:, :, 0, :].mean(axis=1)
acc, cnt = onp.zeros((len(x), 2)), onp.zeros(len(x))
onp.add.at(acc, c.ravel(), onp.repeat(cell_grad, c.shape[1], axis=0))
onp.add.at(cnt, c.ravel(), 1)
speed = onp.linalg.norm(acc / cnt[:, None], axis=1) / pf.U
tri = Triangulation(x[:, 0], x[:, 1], tris)

fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.4, 3.1), gridspec_kw={"width_ratios": [1.15, 1]})

pc = ax.tripcolor(tri, speed, shading="gouraud", vmin=0, vmax=2, rasterized=True)
ax.tricontour(tri, phi, levels=24, colors="k", linewidths=0.45, linestyles="solid")
ax.add_patch(plt.Circle((0, 0), pf.a, fill=False, edgecolor="k", lw=0.8))
ax.set_aspect("equal")
ax.set_xlim(-pf.L, pf.L); ax.set_ylim(-pf.L, pf.L)
ax.set_xticks([-2, -1, 0, 1, 2]); ax.set_yticks([-2, -1, 0, 1, 2])
ax.set_xlabel("$x$"); ax.set_ylabel("$y$")
cb = clean_colorbar(fig.colorbar(pc, ax=ax, fraction=0.046, pad=0.04, ticks=[0, 0.5, 1, 1.5, 2]))
cb.set_label(r"$|\nabla\phi|\,/\,U$")
panel_label(ax, "a", dx=-0.2)

th, cp = pf.surface_cp(mesh, phi)
t = onp.linspace(-onp.pi, onp.pi, 400)
bx.plot(t, 1 - 4 * onp.sin(t) ** 2, color="k", lw=1.2, label=r"exact, $1-4\sin^2\theta$")
bx.plot(th[::2], cp[::2], "o", ms=4, color=NPG["red"], mec="none", label="FEAX")
bx.set_xlim(-onp.pi, onp.pi); bx.set_ylim(-3.2, 2.3)
bx.set_yticks([-3, -2, -1, 0, 1])
bx.set_xticks([-onp.pi, -onp.pi / 2, 0, onp.pi / 2, onp.pi])
bx.set_xticklabels([r"$-\pi$", r"$-\pi/2$", r"$0$", r"$\pi/2$", r"$\pi$"])
bx.set_xlabel(r"$\theta$"); bx.set_ylabel(r"$C_p$")
bx.legend(loc="upper center", ncol=2, handlelength=1.6, columnspacing=1.2, borderaxespad=0.1)
panel_label(bx, "b", dx=-0.2)

fig.tight_layout(w_pad=2.5)
fig.savefig(ROOT / "docs/static/img/tutorials/potential_flow.png")
