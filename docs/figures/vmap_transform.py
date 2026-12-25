"""Figure for docs/basic/vmap_transform.md: the SIMP cantilever of the tutorial, solved for
40 densities in one vmapped call.

    PYTHONPATH=. python3 docs/figures/vmap_transform.py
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
from docs_plot import use_style, panel_label, clean_colorbar, NPG, npg_diverging  # noqa: E402

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as np
import feax as fe

# --- the tutorial's model, unchanged ------------------------------------------------
E0, E_eps, nu, p, T = 70e3, 1e-3, 0.3, 3, 1e2
mesh = fe.mesh.box_mesh((2, 1, 1), mesh_size=0.1)
left = lambda point: np.isclose(point[0], 0, atol=1e-5)
right = lambda point: np.isclose(point[0], 2, atol=1e-5)


class DensityElasticityProblem(fe.problem.Problem):
    def get_tensor_map(self):
        def stress(u_grad, rho):
            E = (E0 - E_eps) * rho ** p + E_eps
            mu = E / (2.0 * (1.0 + nu))
            lam = E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
            strain = 0.5 * (u_grad + u_grad.T)
            return lam * np.trace(strain) * np.eye(self.dim) + 2.0 * mu * strain
        return stress

    def get_surface_maps(self):
        def traction_map(u, surface_quad_point, traction_magnitude):
            return np.array([0.0, 0.0, -traction_magnitude])
        return [traction_map]


problem = DensityElasticityProblem(mesh=mesh, vec=3, dim=3, ele_type='HEX8', gauss_order=2,
                                   location_fns=[right])
bc = fe.DCboundary.DirichletBCConfig([
    fe.DCboundary.DirichletBCSpec(location=left, component='all', value=0.0)]).create_bc(problem)
ts = fe.TracedStructure.from_problem(problem)
sample = fe.TracedParams(volume_vars=[fe.TracedParams.create_uniform_volume_var(problem, 0.5)],
                         surface_vars=[(fe.TracedParams.create_uniform_surface_var(problem, T),)])
solver = fe.create_solver(problem, bc, fe.DirectSolverOptions(), linear=True,
                          traced_params=sample, traced_structure=ts)


def single_solve(density):
    iv = fe.TracedParams(
        volume_vars=[fe.TracedParams.create_uniform_volume_var(problem, density)],
        surface_vars=[(fe.TracedParams.create_uniform_surface_var(problem, T),)])
    return solver(iv, fe.zero_like_initial_guess(problem, bc), traced_structure=ts)


solve_vmap_jit = jax.jit(jax.vmap(single_solve))
density_values = np.linspace(0.1, 1.0, 40)
jax.block_until_ready(solve_vmap_jit(density_values))
t0 = time.perf_counter()
sols = jax.block_until_ready(solve_vmap_jit(density_values))
print(f"40 solves in {time.perf_counter() - t0:.3f} s after compilation, "
      f"{problem.num_total_dofs_all_vars} DOFs each")
u_all = onp.asarray(sols).reshape(len(density_values), -1, 3)
rho = onp.asarray(density_values)

# --- post-processing ---------------------------------------------------------------------
x = onp.asarray(mesh.points)
tip = onp.isclose(x[:, 0], 2.0)
w_tip = u_all[:, tip, 2].mean(axis=1)                            # mean tip deflection (+z)
E_rho = (E0 - E_eps) * rho ** p + E_eps
w_scaled = w_tip[-1] * E_rho[-1] / E_rho                         # exact 1/E(rho) scaling
print(f"max deviation from w(1) E(1)/E(rho): {onp.abs(w_tip / w_scaled - 1).max():.1e}")
I, G = 1 / 12, E0 / (2 * (1 + nu))
w_beam = T * 2 ** 3 / (3 * E0 * I) + T * 2 / ((5 / 6) * G)       # Timoshenko, rho = 1
print(f"rho = 1: FE tip {w_tip[-1]:.4e}, Timoshenko {w_beam:.4e}")

xi, yi, zi = (onp.unique(onp.round(x[:, k], 9)) for k in range(3))
idx = onp.lexsort((onp.round(x[:, 2], 9), onp.round(x[:, 1], 9), onp.round(x[:, 0], 9)))
k_half = int(onp.argmin(onp.abs(rho - 0.5)))
U = u_all[k_half][idx].reshape(len(xi), len(yi), len(zi), 3)
g = onp.stack([onp.stack(onp.gradient(U[..., a], xi, yi, zi), -1) for a in range(3)], -2)
eps = 0.5 * (g + onp.swapaxes(g, -1, -2))
Eh = E_rho[k_half]
lam, mu = Eh * nu / ((1 + nu) * (1 - 2 * nu)), Eh / (2 * (1 + nu))
sxx = lam * onp.trace(eps, axis1=-2, axis2=-1) + 2 * mu * eps[..., 0, 0]
j = len(yi) // 2
X, Z = onp.meshgrid(xi, zi, indexing="ij")
scale = 0.3 / onp.abs(U[..., 2]).max()                           # tip drawn 0.3 up
Xd, Zd = X + scale * U[:, j, :, 0], Z + scale * U[:, j, :, 2]

# --- figure ------------------------------------------------------------------------------
use_style()
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"width_ratios": [1.2, 1]})
lim = float(onp.percentile(onp.abs(sxx[:, j, :]), 99.5))
ax.plot([0, 2, 2, 0, 0], [0, 0, 1, 1, 0], color="0.6", lw=0.8)
pc = ax.pcolormesh(Xd, Zd, sxx[:, j, :], cmap=npg_diverging(), vmin=-lim, vmax=lim,
                   shading="gouraud", rasterized=True)
ax.plot([0, 0], [-0.15, 1.15], color="0.2", lw=1.6)
ax.set_aspect("equal")
ax.set(xlim=(-0.1, 2.1), ylim=(-0.15, 1.45), xlabel=r"$x$", ylabel=r"$z$")
cb = fig.colorbar(pc, ax=ax, fraction=0.04, pad=0.03, extend="both")
cb.set_label(fr"$\sigma_{{xx}}$ at $\rho = {rho[k_half]:.2f}$")
clean_colorbar(cb)
bx.loglog(rho, w_scaled, color="0.2", lw=1.0, label=r"$w(1)\,E(1)/E(\rho)$")
bx.loglog(rho, w_tip, "o", ms=3.5, color=NPG["red"], label="FEAX, one vmap call")
bx.set(xlabel=r"density $\rho$", ylabel=r"tip deflection $u_z$")
bx.legend(frameon=False, loc="upper right", fontsize=7, handlelength=1.5)
panel_label(ax, "a", dx=-0.12)
panel_label(bx, "b", dx=-0.25)
fig.tight_layout()
out = ROOT / "docs/static/img/tutorials/vmap_transform.png"
fig.savefig(out, dpi=200, transparent=True)
print(out)
