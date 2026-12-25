"""Figure for docs/advanced/batched_solves.md: the page's cantilever, an lhs batch of designs
(log-normal modulus fields) through fe.vmap against one direct solve per design, and the CG
iterations of the batch as the modulus spread grows.

    PYTHONPATH=. python3 docs/figures/batched_solves.py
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
from docs_plot import use_style, panel_label, NPG  # noqa: E402

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import feax as fe


# --- the page's full example -----------------------------------------------------------------
class Elasticity(fe.Problem):
    def get_tensor_map(self):
        def stress(u_grad, E):
            nu = 0.3
            mu = E / (2 * (1 + nu))
            lam = E * nu / ((1 + nu) * (1 - 2 * nu))
            eps = 0.5 * (u_grad + u_grad.T)
            return lam * jnp.trace(eps) * jnp.eye(3) + 2 * mu * eps
        return stress

    def get_surface_maps(self):
        return [lambda u, x, t: jnp.array([0.0, 0.0, -t])]


mesh = fe.mesh.box_mesh((2.0, 0.5, 0.5), mesh_size=0.25, element_type="HEX8")
right = lambda p: jnp.isclose(p[0], 2.0, atol=1e-6)
problem = Elasticity(mesh, vec=3, dim=3, ele_type="HEX8", location_fns=[right])
bc = fe.DirichletBCConfig([fe.DirichletBCSpec(
    lambda p: jnp.isclose(p[0], 0.0, atol=1e-6), "all", 0.0)]).create_bc(problem)
ts = fe.TracedStructure.from_problem(problem)
u0 = fe.zero_like_initial_guess(problem, bc)
n_nodes = mesh.points.shape[0]
t1 = fe.TracedParams.create_uniform_surface_var(problem, 1e-3)
tp0 = fe.TracedParams(volume_vars=(jnp.ones(n_nodes),), surface_vars=[(t1,)])
solver = fe.create_solver(problem, bc, fe.DirectSolverOptions(), linear=True,
                          traced_params=tp0, traced_structure=ts)
CG = fe.KrylovSolverOptions(solver="cg", tol=1e-8, maxiter=500)
designs = fe.vmap(solver, in_axes=0, return_info=True, options=CG,
                  preconditioner=fe.shared_factor())             # needs cuDSS (GPU)
designs_jacobi = fe.vmap(solver, in_axes=0, return_info=True, options=CG,
                         preconditioner=fe.jacobi())
tip = onp.asarray(jax.vmap(right)(mesh.points))


def batch(sigma, N, key=1, fn=designs):
    E = jnp.exp(sigma * jax.random.normal(jax.random.PRNGKey(key), (N, n_nodes)))
    loads = jnp.stack([t1] * N)
    U, info = fn(fe.TracedParams(volume_vars=(E,), surface_vars=[(loads,)]), u0, ts)
    return E, onp.asarray(U.dofs).reshape(N, -1, 3), info


# a: 40 designs at the page's spread (0.2), each against its own direct solve
E, U, info = batch(0.2, 40)
w_batch = U[:, tip, 2].mean(1)
w_direct = onp.array([
    onp.asarray(solver(fe.TracedParams(volume_vars=(E[k],), surface_vars=[(t1,)]), u0,
                        traced_structure=ts).dofs).reshape(-1, 3)[tip, 2].mean()
    for k in range(len(E))])
print(f"sigma 0.2: max rel. diff batch vs direct {onp.abs(w_batch / w_direct - 1).max():.1e}; "
      f"CG iterations {onp.asarray(info.iterations).min()}-{onp.asarray(info.iterations).max()}")

# b: CG iterations of the batch against the spread of the modulus field
sig = onp.array([0.05, 0.1, 0.2, 0.4, 0.8, 1.2])
its, its_j = [], []
for s_ in sig:
    for fn, store, name in ((designs, its, "shared_factor"), (designs_jacobi, its_j, "jacobi")):
        _, _, inf = batch(float(s_), 20, key=2, fn=fn)
        it = onp.asarray(inf.iterations)
        store.append((onp.median(it), it.min(), it.max()))
        print(f"sigma {s_:4.2f} {name:13s}: CG iterations median {onp.median(it):.0f} "
              f"(min {it.min()}, max {it.max()}), converged {bool(onp.asarray(inf.converged).all())}")
its_j = onp.array(its_j)
its = onp.array(its)

# --- figure ------------------------------------------------------------------------------
use_style()
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.9))
lo, hi = w_direct.min() * 0.99, w_direct.max() * 1.01
ax.plot([lo, hi], [lo, hi], color="0.6", lw=0.8)
ax.plot(w_direct, w_batch, "o", ms=4, color=NPG["red"])
ax.set(xlabel=r"tip $u_z$, one direct solve per design", ylabel=r"tip $u_z$, one fe.vmap call",
       xlim=(lo, hi), ylim=(lo, hi))
ax.set_aspect("equal")
for arr, col, lab in ((its_j, "0.5", "fe.jacobi()"), (its, NPG["navy"], "fe.shared_factor()")):
    bx.errorbar(sig, arr[:, 0], yerr=[arr[:, 0] - arr[:, 1], arr[:, 2] - arr[:, 0]], fmt="o-",
                ms=4, lw=1.0, capsize=2, color=col, label=lab)
bx.set_yscale("log")
bx.set(xlabel=r"spread of $\log E$ ($\sigma$)", ylabel="CG iterations per design")
bx.legend(frameon=False, loc="lower right", fontsize=8)
panel_label(ax, "a", dx=-0.3)
panel_label(bx, "b", dx=-0.2)
fig.tight_layout()
out = ROOT / "docs/static/img/tutorials/batched_solves.png"
fig.savefig(out, dpi=200, transparent=True)
print(out)
