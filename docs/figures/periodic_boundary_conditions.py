"""Figure for docs/advanced/periodic_boundary_conditions.md: the page's periodic Poisson
problem solved as written, drawn over two periods, and its two periodic edges compared.

    PYTHONPATH=. python3 docs/figures/periodic_boundary_conditions.py
"""
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from docs_plot import use_style, panel_label, clean_colorbar, NPG, npg_cmap  # noqa: E402

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as np
import feax as fe
import feax.flat as flat


# --- the page's complete code, unchanged (without the file output) ----------------------
class PoissonParametric(fe.problem.Problem):
    def get_tensor_map(self):
        def tensor_map(u_grad, theta):
            return theta * u_grad
        return tensor_map

    def get_mass_map(self):
        def mass_map(u, x, theta):
            dx = x[0] - 0.5
            dy = x[1] - 0.5
            val = x[0] * np.sin(5.0 * np.pi * x[1]) + np.exp(-(dx * dx + dy * dy) / 0.02)
            return np.array([-val])
        return mass_map


Nx, Ny = 32, 32
mesh = fe.mesh.rectangle_mesh(Nx=Nx, Ny=Ny, domain_x=1.0, domain_y=1.0)
problem = PoissonParametric(mesh=mesh, vec=1, dim=2, ele_type='QUAD4', location_fns=[])
periodic_pairing = flat.pbc.PeriodicPairing(
    location_master=lambda p: np.isclose(p[0], 0.0, atol=1e-5),
    location_slave=lambda p: np.isclose(p[0], 1.0, atol=1e-5),
    mapping=lambda p: np.array([p[0] + 1.0, p[1]]), vec=0)
P = flat.pbc.prolongation_matrix([periodic_pairing], mesh, vec=1)
bc = fe.DCboundary.DirichletBCConfig([
    fe.DCboundary.DirichletBCSpec(lambda p: np.isclose(p[1], 0.0, atol=1e-5), 0, 0.0),
    fe.DCboundary.DirichletBCSpec(lambda p: np.isclose(p[1], 1.0, atol=1e-5), 0, 0.0),
]).create_bc(problem)
traced_params = fe.TracedParams(
    volume_vars=(fe.TracedParams.create_uniform_volume_var(problem, 1.0),), surface_vars=())
solver = fe.create_solver(problem, bc, solver_options=fe.KrylovSolverOptions(solver="cg", tol=1e-8),
                          linear=True, projection=P)
sol_full = solver(traced_params, np.zeros(problem.num_total_dofs_all_vars))
u = onp.asarray(sol_full.field(0))[:, 0]

# --- post-processing ---------------------------------------------------------------------
x = onp.asarray(mesh.points)
xi, yi = onp.unique(onp.round(x[:, 0], 9)), onp.unique(onp.round(x[:, 1], 9))
idx = onp.lexsort((onp.round(x[:, 1], 9), onp.round(x[:, 0], 9)))
U = u[idx].reshape(len(xi), len(yi))
gap = onp.abs(U[0] - U[-1]).max()
print(f"max |u(0,y) - u(1,y)| = {gap:.1e}, max |u| = {onp.abs(U).max():.4f}")
X2 = onp.concatenate([xi, xi[1:] + 1.0])                 # two periods, shared edge once
U2 = onp.concatenate([U, U[1:]], axis=0)
Xg, Yg = onp.meshgrid(X2, yi, indexing="ij")

# --- figure ------------------------------------------------------------------------------
use_style()
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [2.1, 1]})
lim = onp.abs(U2).max()
pc = ax.pcolormesh(Xg, Yg, U2, cmap=npg_cmap("red"), vmin=0, vmax=lim, shading="gouraud",
                   rasterized=True)
ax.contour(Xg, Yg, U2, levels=onp.linspace(0, lim, 9)[1:-1], colors="w", linewidths=0.4)
for xv in (0, 1, 2):
    ax.axvline(xv, color="0.2", lw=0.8, ls="--" if xv == 1 else "-")
ax.set_aspect("equal")
ax.set(xlabel=r"$x$", ylabel=r"$y$", xticks=[0, 0.5, 1, 1.5, 2], yticks=[0, 0.5, 1])
cb = fig.colorbar(pc, ax=ax, fraction=0.025, pad=0.02)
cb.set_label(r"$u$")
clean_colorbar(cb)
bx.plot(U[0], yi, color="0.2", lw=1.0, label=r"$u(0, y)$")
bx.plot(U[-1][::2], yi[::2], "o", ms=3.5, color=NPG["red"], label=r"$u(1, y)$")
bx.axvline(0, color="0.8", lw=0.6)
bx.set(xlabel=r"$u$", ylabel=r"$y$", ylim=(0, 1))
bx.legend(frameon=False, loc="upper right", fontsize=8)
panel_label(ax, "a", dx=-0.07, dy=1.04)
panel_label(bx, "b", dx=-0.3, dy=1.04)
fig.tight_layout()
out = ROOT / "docs/static/img/tutorials/periodic_boundary_conditions.png"
fig.savefig(out, dpi=200, transparent=True)
print(out)
