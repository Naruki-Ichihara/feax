"""Figure for docs/basic/linear_elasticity.md: the cantilever of the tutorial, solved as
written there, against Euler-Bernoulli beam theory.

    JAX_PLATFORMS=cpu PYTHONPATH=. python3 docs/figures/linear_elasticity.py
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
from docs_plot import use_style, panel_label, clean_colorbar, NPG, npg_diverging  # noqa: E402

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as np
import feax as fe

# --- the tutorial's model, unchanged ------------------------------------------------
E, nu, traction, tol = 70e3, 0.3, 1e-3, 1e-5
L, W, H = 100, 10, 10
mesh = fe.mesh.box_mesh((L, W, H), mesh_size=1)
left = lambda point: np.isclose(point[0], 0., tol)
right = lambda point: np.isclose(point[0], L, tol)


class LinearElasticity(fe.problem.Problem):
    def get_energy_density(self):
        def psi(u_grad, *args):
            mu = E / (2. * (1. + nu))
            lmbda = E * nu / ((1 + nu) * (1 - 2 * nu))
            epsilon = 0.5 * (u_grad + u_grad.T)
            return 0.5 * lmbda * np.trace(epsilon) ** 2 + mu * np.sum(epsilon * epsilon)
        return psi

    def get_surface_maps(self):
        def surface_map(u, x, traction_mag):
            return np.array([0., 0., traction_mag])
        return [surface_map]


problem = LinearElasticity(mesh, vec=3, dim=3, location_fns=[right])
bc = fe.DCboundary.DirichletBCConfig([
    fe.DCboundary.DirichletBCSpec(location=left, component="all", value=0.)]).create_bc(problem)
traction_array = fe.TracedParams.create_uniform_surface_var(problem, traction)
traced_params = fe.TracedParams(volume_vars=(), surface_vars=[(traction_array,)])
ts = fe.TracedStructure.from_problem(problem)
solver = fe.create_solver(problem, bc, solver_options=fe.DirectSolverOptions(), linear=True,
                          traced_params=traced_params, traced_structure=ts)
sol = solver(traced_params, fe.zero_like_initial_guess(problem, bc), traced_structure=ts)
u = onp.asarray(problem.unflatten_fn_sol_list(sol)[0])
x = onp.asarray(mesh.points)

# --- beam theory: tip load P = t W H (pushes -z), I = W H^3 / 12 ----------------------
P, I = traction * W * H, W * H ** 3 / 12
G = E / (2 * (1 + nu))
xs = onp.linspace(0, L, 200)
w_eb = P * xs ** 2 * (3 * L - xs) / (6 * E * I)
w_tim = w_eb + P * xs / ((5 / 6) * G * W * H)          # + shear (Timoshenko, k = 5/6)
axis = onp.isclose(x[:, 1], W / 2) & onp.isclose(x[:, 2], H / 2)
o = onp.argsort(x[axis, 0])
xc, wc = x[axis, 0][o], -u[axis, 2][o]
tip_fe, tip_eb, tip_tim = wc[-1], w_eb[-1], w_tim[-1]
print(f"tip deflection: FE {tip_fe:.4e}, Euler-Bernoulli {tip_eb:.4e} ({tip_fe / tip_eb - 1:+.1%}), "
      f"Timoshenko {tip_tim:.4e} ({tip_fe / tip_tim - 1:+.1%}); {len(mesh.cells)} HEX8 cells")

# --- stresses on the structured box grid: strain by central differences ---------------
xi, yi, zi = (onp.unique(onp.round(x[:, k], 9)) for k in range(3))
idx = onp.lexsort((onp.round(x[:, 2], 9), onp.round(x[:, 1], 9), onp.round(x[:, 0], 9)))
U = u[idx].reshape(len(xi), len(yi), len(zi), 3)                 # U[i, j, k] at (xi, yi, zi)
grad = onp.stack([onp.stack(onp.gradient(U[..., a], xi, yi, zi), -1) for a in range(3)], -2)
eps = 0.5 * (grad + onp.swapaxes(grad, -1, -2))
lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
sxx = lam * onp.trace(eps, axis1=-2, axis2=-1) + 2 * mu * eps[..., 0, 0]
j = len(yi) // 2                                                 # mid plane y = W / 2
X, Z = onp.meshgrid(xi, zi, indexing="ij")
scale = 0.25 * L / onp.abs(U[..., 2]).max()                      # tip drawn L/4 down
Xd, Zd = X + scale * U[:, j, :, 0], Z + scale * U[:, j, :, 2]
s_root = P * L * (H / 2) / I                                     # beam theory, at the root

# --- figure ------------------------------------------------------------------------------
use_style()
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.4, 2.7), gridspec_kw={"width_ratios": [1.35, 1]})
lim = float(onp.percentile(onp.abs(sxx[:, j, :]), 99.5))      # the clamp corners are singular
cmap = npg_diverging()
ax.plot([0, L, L, 0, 0], [0, 0, H, H, 0], color="0.6", lw=0.8, zorder=1)   # undeformed outline
pc = ax.pcolormesh(Xd, Zd, sxx[:, j, :], cmap=cmap, vmin=-lim, vmax=lim, shading="gouraud",
                   rasterized=True, zorder=2)
ax.plot([0, 0], [-4, H + 4], color="0.2", lw=1.6)                # the clamped end
ax.set_aspect("equal")
ax.set(xlim=(-3, L + 3), ylim=(-0.25 * L - 3, H + 4), xlabel=r"$x$", ylabel=r"$z$")
ax.set_yticks([-20, 0, H])
cb = fig.colorbar(pc, ax=ax, orientation="horizontal", fraction=0.05, pad=0.28, aspect=22,
                  shrink=0.6, extend="both")
cb.set_label(r"$\sigma_{xx}$")
clean_colorbar(cb)
bx.plot(xs, w_eb * 1e4, color="0.2", lw=1.0, label="Euler–Bernoulli")
bx.plot(xs, w_tim * 1e4, color="0.2", lw=1.0, ls="--", label="Timoshenko")
bx.plot(xc[::4], wc[::4] * 1e4, "o", ms=3.5, color=NPG["red"], label="FEAX")
bx.set(xlabel=r"$x$", ylabel=r"deflection $-u_z$ $(\times 10^{-4})$", xlim=(0, L), ylim=(0, None))
bx.legend(frameon=False, loc="upper left")
panel_label(ax, "a", dx=-0.1, dy=1.0)
panel_label(bx, "b", dx=-0.3)
fig.tight_layout()
out = ROOT / "docs/static/img/tutorials/linear_elasticity.png"
fig.savefig(out, dpi=200, transparent=True)
print(out, f"sigma_xx at the root: FE max {float(onp.abs(sxx[1, j, :]).max()):.4f}, beam {s_root:.4f}")
