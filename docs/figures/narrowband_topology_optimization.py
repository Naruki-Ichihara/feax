"""Figure for docs/advanced/narrowband_topology_optimization.md: a truss-like density on a 2D
grid, the narrow band (material cells plus one margin ring) that fe.NarrowBand extracts, and
the band solve against the full-domain solve as the void stiffness goes to zero.

    PYTHONPATH=. python3 docs/figures/narrowband_topology_optimization.py
"""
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
import jax.numpy as np
import feax as fe

LX, LY, NX, NY = 2.0, 1.0, 120, 60
mesh = fe.mesh.rectangle_mesh(Nx=NX, Ny=NY, domain_x=LX, domain_y=LY)
pts, cells = onp.asarray(mesh.points), onp.asarray(mesh.cells)
cen = pts[cells].mean(1)

# a truss: struts of half-width 0.04 between these joints (a simple cantilever truss)
J = onp.array([[0, 0.05], [0, 0.95], [0.67, 0.2], [0.67, 0.8], [1.33, 0.35], [1.33, 0.65],
               [2.0, 0.5]])
S = [(0, 2), (1, 3), (2, 3), (0, 3), (2, 4), (3, 5), (4, 5), (2, 5), (4, 6), (5, 6)]


def seg_dist(p, a, b):
    t = onp.clip(((p - a) @ (b - a)) / ((b - a) @ (b - a)), 0, 1)
    return onp.linalg.norm(p - (a + t[:, None] * (b - a)), axis=1)


d = onp.min([seg_dist(cen, J[i], J[k]) for i, k in S], axis=0)
solid = d <= 0.04
band = fe.NarrowBand.from_field(mesh, solid.astype(float), 0.5, margin=1, cell_field=True)
in_band = onp.zeros(len(cells), bool)
in_band[onp.asarray(band.active_cells)] = True
print(f"{solid.sum()} solid cells, band {band.num_active_cells} of {len(cells)} cells, "
      f"{band.num_band_nodes} of {len(pts)} nodes")


class Elasticity(fe.Problem):
    def get_tensor_map(self):
        def stress(u_grad, E):
            nu = 0.3
            mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
            eps = 0.5 * (u_grad + u_grad.T)
            return lam * np.trace(eps) * np.eye(2) + 2 * mu * eps
        return stress

    def get_surface_maps(self):
        return [lambda u, x, t: np.array([0.0, t])]


clamp = lambda p: np.isclose(p[0], 0.0, atol=1e-6)
load = lambda p: np.isclose(p[0], LX, atol=1e-6) & (np.abs(p[1] - 0.5) <= 0.04)


def solve(m, E_cells):
    pb = Elasticity(m, vec=2, dim=2, ele_type="QUAD4", location_fns=[load])
    bc = fe.DirichletBCConfig([fe.DirichletBCSpec(clamp, "all", 0.0)]).create_bc(pb)
    tp = fe.TracedParams(volume_vars=(np.asarray(E_cells),),
                         surface_vars=[(fe.TracedParams.create_uniform_surface_var(pb, 1.0),)])
    s = fe.create_solver(pb, bc, solver_options=fe.DirectSolverOptions(), linear=True,
                         traced_params=tp)
    return onp.asarray(s(tp, fe.zero_like_initial_guess(pb, bc)).dofs).reshape(-1, 2)


tip = onp.isclose(pts[:, 0], LX) & onp.isclose(pts[:, 1], 0.5)
rows, u_full_last = [], None
for emin in (1e-1, 1e-2, 1e-3, 1e-4, 1e-5, 1e-6):
    E = onp.where(solid, 1.0, emin)
    u_full = solve(mesh, E)
    u_band = onp.asarray(band.scatter_sol(solve(band.mesh, E[onp.asarray(band.active_cells)]).ravel(),
                                          vec=2)).reshape(-1, 2)
    nodes = onp.unique(cells[solid])
    err = onp.abs(u_band[nodes] - u_full[nodes]).max() / onp.abs(u_full[nodes]).max()
    rows.append((emin, err, u_full[tip, 1][0]))
    print(f"E_void {emin:.0e}: max |u_band - u_full| / max |u| on the solid = {err:.2e}, "
          f"tip u_y {u_full[tip, 1][0]:.4f}")
    u_full_last = u_full
rows = onp.array(rows)

# --- figure ------------------------------------------------------------------------------
use_style()
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.5, 1]})
P = pts[cells]
ax.add_collection(PolyCollection(P[in_band & ~solid], facecolor=NPG["cyan"], edgecolor="none",
                                 alpha=0.45, label="margin ring"))
ax.add_collection(PolyCollection(P[solid], facecolor=NPG["navy"], edgecolor="none",
                                 label="material"))
ax.plot([0, LX, LX, 0, 0], [0, 0, LY, LY, 0], color="0.6", lw=0.6)
ax.plot([0, 0], [-0.03, LY + 0.03], color="0.2", lw=1.6)
ax.annotate("", xy=(LX + 0.03, 0.22), xytext=(LX + 0.03, 0.5),       # the load acts downward
            arrowprops=dict(arrowstyle="-|>", color=NPG["red"], lw=1.2))
ax.set_aspect("equal")
ax.set(xlim=(-0.05, LX + 0.1), ylim=(-0.05, LY + 0.05), xlabel=r"$x$", ylabel=r"$y$")
ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, fontsize=8)
bx.loglog(rows[:, 0], rows[:, 1], "o-", ms=4, lw=1.0, color=NPG["red"], label="on the material nodes")
bx.loglog(rows[:, 0], rows[0, 1] * rows[:, 0] / rows[0, 0], color="0.6", lw=0.8, ls="--",
          label=r"$\propto E_{\mathrm{void}}$")
bx.set(xlabel=r"void stiffness $E_{\mathrm{void}} / E_{\mathrm{solid}}$",
       ylabel="band vs full, rel. difference")
bx.legend(frameon=False, loc="upper left", fontsize=8)
panel_label(ax, "a", dx=-0.1)
panel_label(bx, "b", dx=-0.25)
fig.tight_layout()
out = ROOT / "docs/static/img/tutorials/narrowband_topology_optimization.png"
fig.savefig(out, dpi=200, transparent=True)
print(out)
