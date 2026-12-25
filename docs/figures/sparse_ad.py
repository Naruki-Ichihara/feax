"""Figure for docs/advanced/sparse_ad.md: the merged Jacobian pattern of the page's cubic-spring
example (mesh connectivity plus the couplings of the extra residual), and the number of
colors (AD passes) for the connectivity pattern of growing meshes.

    PYTHONPATH=. python3 docs/figures/sparse_ad.py
"""
import sys
import time
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
from docs_plot import use_style, panel_label, NPG  # noqa: E402

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import asdex
import feax as fe
from feax import asd


# --- the page's cubic-spring example -------------------------------------------------------
class Elasticity(fe.Problem):
    def get_tensor_map(self):
        def stress(u_grad, E):
            nu = 0.3
            mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
            eps = 0.5 * (u_grad + u_grad.T)
            return lam * jnp.trace(eps) * jnp.eye(3) + 2 * mu * eps
        return stress


grid = fe.StructuredGrid((4, 3, 3))
mesh = grid.to_mesh()
problem = Elasticity(mesh, vec=3, dim=3, ele_type="HEX8")
tp = fe.TracedParams(volume_vars=(jnp.full(len(mesh.cells), 100.0),))
bc = fe.DirichletBCConfig([
    fe.DirichletBCSpec(lambda p: jnp.isclose(p[0], 0.0), "all", 0.0),
    fe.DirichletBCSpec(lambda p: jnp.isclose(p[0], 4.0), "x", 0.05),
]).create_bc(problem)
i = int(grid.node_id(0, 1, 1)) * 3 + 1
j = int(grid.node_id(4, 2, 2)) * 3 + 1
g = int(grid.node_id(2, 1, 1)) * 3


def extra_residual_fn(sol):
    d = sol[i] - sol[j]
    f = 5.0 * (d + d ** 3)
    r = jnp.zeros_like(sol)
    r = r.at[i].add(f).at[j].add(-f)
    return r.at[g].add(2.0 * sol[g] ** 3 + 0.5 * sol[g])


bulk = asd.connectivity_pattern(problem)
_, extra = asd.sparse_jacobian_fn(extra_residual_fn, jnp.ones(problem.num_total_dofs_all_vars))
outside = extra.multiply(bulk) != extra                         # entries the mesh lacks
outside = (extra - extra.multiply(bulk)).tocoo()
print(f"bulk pattern: {bulk.nnz} nonzeros, {bulk.shape[0]} DOFs; extra residual: {extra.nnz} "
      f"entries, {outside.nnz} outside the mesh pattern")

# solve on the assembled (direct) and hybrid (Krylov) paths: same answer
ig = fe.zero_like_initial_guess(problem, bc)
s_dir = fe.create_solver(problem, bc, solver_options=fe.DirectSolverOptions(),
                         newton_options=fe.NewtonOptions(tol=1e-10, max_iter=30),
                         extra_residual_fn=extra_residual_fn, traced_params=tp)(tp, ig)
s_kry = fe.create_solver(problem, bc, solver_options=fe.KrylovSolverOptions(solver="cg", tol=1e-12),
                         newton_options=fe.NewtonOptions(tol=1e-10, max_iter=30),
                         extra_residual_fn=extra_residual_fn, traced_params=tp)(tp, ig)
print(f"direct vs Krylov path: max diff {float(jnp.abs(s_dir.flat - s_kry.flat).max()):.1e}")


# --- colors of the FE connectivity pattern against mesh size -------------------------------
class Elastic2D(fe.Problem):
    def get_tensor_map(self):
        return lambda u_grad: 0.5 * (u_grad + u_grad.T)


rows = []
for n in (4, 8, 16, 32, 64, 128):
    m2 = fe.mesh.rectangle_mesh(Nx=n, Ny=n)
    p2 = Elastic2D(m2, vec=2, dim=2, ele_type="QUAD4")
    pat = asd.connectivity_pattern(p2)
    col = asdex.jacobian_coloring_from_sparsity(asd._sparsity_from_scipy(pat))
    rows.append((pat.shape[0], col.num_colors, int(onp.diff(pat.indptr).max())))
    print(f"QUAD4 {n:4d}^2: {pat.shape[0]:6d} DOFs, {col.num_colors} colors, "
          f"max row length {rows[-1][2]}")
rows = onp.array(rows)

# --- figure ------------------------------------------------------------------------------
use_style()
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw={"width_ratios": [1, 1.1]})
b = bulk.tocoo()
ax.plot(b.col, b.row, "s", ms=0.6, color="0.65", mew=0)
ax.plot([], [], "s", ms=4, color="0.65", mew=0, label="mesh connectivity")
ax.plot(outside.col, outside.row, "s", ms=4, color=NPG["red"], mew=0,
        label="added by extra_residual_fn")
ax.set(xlim=(-1, bulk.shape[1]), ylim=(bulk.shape[0], -1), xlabel="column (DOF)",
       ylabel="row (DOF)")
ax.set_aspect("equal")
ax.legend(frameon=False, loc="upper center", fontsize=7, markerscale=1.0,
          bbox_to_anchor=(0.5, -0.25), ncol=1)
bx.semilogx(rows[:, 0], rows[:, 1], "o-", ms=4, lw=1.0, color=NPG["red"], label="sparse AD (colors)")
bx.semilogx(rows[:, 0], rows[:, 0], color="0.6", lw=0.8, ls="--", label="dense AD (one per DOF)")
bx.set_yscale("log")
bx.set(xlabel="DOFs (QUAD4 elasticity)", ylabel="AD passes per Jacobian")
bx.legend(frameon=False, loc="upper left", fontsize=8)
panel_label(ax, "a", dx=-0.25)
panel_label(bx, "b", dx=-0.22)
fig.tight_layout()
out = ROOT / "docs/static/img/tutorials/sparse_ad.png"
fig.savefig(out, dpi=200, transparent=True)
print(out)
