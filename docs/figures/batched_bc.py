"""Figure for docs/basic/batched_bc.md: the 10 000 prescribed end displacements of the
tutorial, solved in one vmapped call.

    PYTHONPATH=. python3 docs/figures/batched_bc.py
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
from docs_plot import use_style, panel_label, clean_colorbar, NPG, npg_cmap  # noqa: E402

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as np
import feax as fe

# --- the tutorial's model, unchanged ------------------------------------------------
E, nu = 70e3, 0.3
batch_size = 10000


class LinearElasticity(fe.problem.Problem):
    def get_tensor_map(self):
        def stress(u_grad):
            mu = E / (2.0 * (1.0 + nu))
            lmbda = E * nu / ((1 + nu) * (1 - 2 * nu))
            eps = 0.5 * (u_grad + u_grad.T)
            return lmbda * np.trace(eps) * np.eye(self.dim) + 2 * mu * eps
        return stress


mesh = fe.mesh.rectangle_mesh(Nx=20, Ny=5, domain_x=10.0, domain_y=2.0)
left = lambda p: np.isclose(p[0], 0.0, atol=1e-5)
right = lambda p: np.isclose(p[0], 10.0, atol=1e-5)
problem = LinearElasticity(mesh, vec=2, dim=2, ele_type='QUAD4')
bc = fe.DirichletBCConfig([
    fe.DirichletBCSpec(location=left, component="all", value=0.0),
    fe.DirichletBCSpec(location=right, component="x", value=0.0),
]).create_bc(problem)
ts = fe.TracedStructure.from_problem(problem)
tp = fe.TracedParams(volume_vars=())
solver = fe.create_solver(problem, bc, solver_options=fe.DirectSolverOptions(), linear=True,
                          traced_params=tp, traced_structure=ts)

displacements = np.linspace(0.1, 100, batch_size)
right_nodes = np.argwhere(jax.vmap(right)(mesh.points)).reshape(-1)
right_x_dofs = right_nodes * problem.fes[0].vec
make_bc_vals = lambda d: bc.bc_vals.at[np.searchsorted(bc.bc_rows, right_x_dofs)].set(d)
bc_vals_batch = jax.vmap(make_bc_vals)(displacements)


@jax.jit
def solve_batch(vals_batch):
    return jax.vmap(lambda v: solver(tp, bc=bc.replace_vals(v), traced_structure=ts))(vals_batch)


t0 = time.perf_counter()
u_batch = onp.asarray(solve_batch(bc_vals_batch).field(0))       # (batch, nodes, 2)
t1 = time.perf_counter()
u_batch = onp.asarray(solve_batch(bc_vals_batch).field(0))
t2 = time.perf_counter()
print(f"{batch_size} solves: {t1 - t0:.2f} s with compilation, {t2 - t1:.3f} s after")

# --- post-processing on the structured grid ---------------------------------------------
x = onp.asarray(mesh.points)
d = onp.asarray(displacements)
xi, yi = onp.unique(onp.round(x[:, 0], 9)), onp.unique(onp.round(x[:, 1], 9))
idx = onp.lexsort((onp.round(x[:, 1], 9), onp.round(x[:, 0], 9)))
X, Y = onp.meshgrid(xi, yi, indexing="ij")


def grid(u):
    return u[idx].reshape(len(xi), len(yi), 2)


def sigma_xx(U):
    g = onp.stack([onp.stack(onp.gradient(U[..., a], xi, yi), -1) for a in range(2)], -2)
    eps = 0.5 * (g + onp.swapaxes(g, -1, -2))
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    return lam * (eps[..., 0, 0] + eps[..., 1, 1]) + 2 * mu * eps[..., 0, 0]


# Linearity check across the whole batch: every solution is d times the first, rescaled.
ref = u_batch[0] / d[0]
err = onp.abs(u_batch - d[:, None, None] * ref).max() / onp.abs(u_batch).max()
print(f"max deviation from u(d) = d u(1) over the batch: {err:.1e}")

# --- figure ------------------------------------------------------------------------------
use_style()
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.5, 1]})
U = grid(u_batch[-1])
s = sigma_xx(U) / 1e3
scale = 2.0 / d[-1]                                          # end drawn 2 units to the right
ax.plot([0, 10, 10, 0, 0], [0, 0, 2, 2, 0], color="0.6", lw=0.8)
pc = ax.pcolormesh(X + scale * U[..., 0], Y + scale * U[..., 1], s, cmap=npg_cmap("red"),
                   shading="gouraud", rasterized=True)
Xd, Yd = X + scale * U[..., 0], Y + scale * U[..., 1]
for k in range(len(xi)):
    ax.plot(Xd[k], Yd[k], color="w", lw=0.3)
for k in range(len(yi)):
    ax.plot(Xd[:, k], Yd[:, k], color="w", lw=0.3)
ax.plot([0, 0], [-0.4, 2.4], color="0.2", lw=1.6)
ax.set_aspect("equal")
ax.set(xlim=(-0.5, 12.5), ylim=(-0.5, 2.5), xlabel=r"$x$", ylabel=r"$y$")
cb = fig.colorbar(pc, ax=ax, orientation="horizontal", fraction=0.06, pad=0.32, aspect=25,
                  shrink=0.6)
cb.set_label(r"$\sigma_{xx}$ $(\times 10^{3})$ at $u_x = 100$")
clean_colorbar(cb)

jmid = len(yi) // 2
picks = [0, 2499, 4999, 7499, 9999]
colors = [NPG[c] for c in ("navy", "cyan", "green", "salmon", "red")]
for i, c in zip(picks, colors):
    bx.plot(xi, grid(u_batch[i])[:, jmid, 0], "-o", ms=2.5, lw=1.0, color=c,
            label=fr"$\bar u = {d[i]:.1f}$")
bx.set(xlabel=r"$x$", ylabel=r"$u_x$ at $y = 1$", xlim=(0, 10), ylim=(0, None))
bx.legend(frameon=False, loc="upper left", fontsize=7)
panel_label(ax, "a", dx=-0.08, dy=1.05)
panel_label(bx, "b", dx=-0.25)
fig.tight_layout()
out = ROOT / "docs/static/img/tutorials/batched_bc.png"
fig.savefig(out, dpi=200, transparent=True)
print(out)
print(f"sigma_xx at the middle (x=5, y=1): {s[len(xi)//2, jmid]:.1f} (x1e3); "
      f"plane-strain bar E/(1-nu^2) u/L = {E / (1 - nu**2) * d[-1] / 10 / 1e3:.1f}")
