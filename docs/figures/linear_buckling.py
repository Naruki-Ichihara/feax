"""Figure for docs/advanced/linear_buckling.md: a clamped-free column (plane strain, QUAD8)
in uniform compression; K from fe.get_jacobian, K_g from the initial-stress residual, the
first buckling loads from fe.create_linear_buckling_solver against Euler's formula.

    PYTHONPATH=. python3 docs/figures/linear_buckling.py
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

E, nu = 1.0e3, 0.3
L, h = 10.0, 0.5                                 # slenderness L / h = 20
mesh = fe.mesh.rectangle_mesh(Nx=80, Ny=4, domain_x=L, domain_y=h, ele_type="QUAD8")
pts = onp.asarray(mesh.points)
N_MODES = 4


class Elastic(fe.Problem):
    def get_tensor_map(self):
        def stress(u_grad):
            mu = E / (2 * (1 + nu))
            lam = E * nu / ((1 + nu) * (1 - 2 * nu))
            eps = 0.5 * (u_grad + u_grad.T)
            return lam * jnp.trace(eps) * jnp.eye(2) + 2 * mu * eps
        return stress


SIGMA0 = jnp.diag(jnp.array([-1.0, 0.0]))        # unit axial compression


class InitialStress(fe.Problem):
    """Residual of E_g = int sigma0_ij 1/2 du_k/dx_i du_k/dx_j: its Jacobian is K_g."""
    def get_tensor_map(self):
        return lambda u_grad: u_grad @ SIGMA0


prob_K = Elastic(mesh, vec=2, dim=2, ele_type="QUAD8")
prob_G = InitialStress(mesh, vec=2, dim=2, ele_type="QUAD8")
zero = jnp.zeros((len(pts), 2))
tp = fe.TracedParams(volume_vars=())
K = fe.get_jacobian(prob_K, [zero], tp, fe.TracedStructure.from_problem(prob_K))
Kg = fe.get_jacobian(prob_G, [zero], tp, fe.TracedStructure.from_problem(prob_G))
bc = fe.DirichletBCConfig([fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[0], 0.0, atol=1e-9),
                                              component="all", value=0.0)]).create_bc(prob_K)
free = onp.setdiff1d(onp.arange(prob_K.num_total_dofs_all_vars), onp.asarray(bc.bc_rows))
bf = fe.create_linear_buckling_solver(free, num_modes=N_MODES, solver="sparse")
lam, modes = bf(K, Kg)
lam, modes = onp.asarray(lam), onp.asarray(modes).reshape(N_MODES, -1, 2)

# Euler, clamped-free: P_n = ((2n - 1) pi / 2L)^2 E' I, plane strain E' = E / (1 - nu^2);
# sigma0 = 1 over the depth h, so P = lambda h. Shear (Timoshenko, k = 5/6) as a check.
Ep, I, G = E / (1 - nu ** 2), h ** 3 / 12, E / (2 * (1 + nu))
n = onp.arange(1, N_MODES + 1)
P_euler = ((2 * n - 1) * onp.pi / (2 * L)) ** 2 * Ep * I
P_tim = P_euler / (1 + P_euler / ((5 / 6) * G * h))
P_fe = lam * h
for k in range(N_MODES):
    print(f"mode {k + 1}: FE {P_fe[k]:.5f}  Euler {P_euler[k]:.5f} ({P_fe[k] / P_euler[k] - 1:+.2%})"
          f"  with shear {P_tim[k]:.5f} ({P_fe[k] / P_tim[k] - 1:+.2%})")

# --- figure ------------------------------------------------------------------------------
use_style()
fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.5, 1]})
mid = onp.isclose(pts[:, 1], h / 2)
o = onp.argsort(pts[mid, 0])
cols = [NPG[c] for c in ("navy", "red", "green", "salmon")]
for k in range(3):
    v = modes[k][mid][o, 1]
    v = v / v[onp.argmax(onp.abs(v))]
    ax.plot(pts[mid, 0][o] / L, v, color=cols[k], lw=1.3, label=fr"mode {k + 1}")
    xs = onp.linspace(0, 1, 200)
    kL = (2 * k + 1) * onp.pi / 2
    w = 1 - onp.cos(kL * xs)
    ax.plot(xs, w / w[onp.argmax(onp.abs(w))], color="0.2", lw=0.6, ls="--")
ax.axhline(0, color="0.7", lw=0.6)
ax.plot([0, 0], [-0.3, 1.15], color="0.2", lw=1.6)
ax.set(xlabel=r"$x / L$", ylabel="lateral displacement", xlim=(-0.02, 1.02),
       ylim=(-0.35, 1.15))
ax.plot([], [], color="0.2", lw=0.6, ls="--", label="Euler mode")
ax.legend(frameon=False, loc="lower center", fontsize=7, ncol=4)

bx.plot(n, P_euler, "s", ms=7, mfc="none", mec="0.6", label="Euler")
bx.plot(n, P_tim, "D", ms=6, mfc="none", mec="0.2", label="Euler with shear")
bx.plot(n, P_fe, "o", ms=4, color=NPG["red"], label="FEAX")
bx.set_yscale("log")
bx.set(xlabel="mode $n$", ylabel=r"critical load $P_n$", xticks=n)
bx.legend(frameon=False, loc="lower right")
panel_label(ax, "a", dx=-0.13)
panel_label(bx, "b", dx=-0.3)
fig.tight_layout()
out = ROOT / "docs/static/img/tutorials/linear_buckling.png"
fig.savefig(out, dpi=200, transparent=True)
print(out)
