"""Arc-length continuation through a snap-back: a bar with one softening cell.

A bar of N HEX8 cells in series is pulled at its end; the load factor ``lam`` is the end
displacement. The cell at the fixed end softens, s(e) = E e exp(-e / e0); the others stay
linear elastic, so once the soft cell passes its peak stress they unload and give back
length. With enough elastic length the end displacement must *decrease* while the soft cell
keeps stretching: the path snaps back. Taking the soft cell's strain e as the parameter,

    lam(e) = h e + (N - 1) h s(e) / E,        force = s(e),

so every computed point can be checked against the exact path.

Two runs:

* displacement control: Newton's method at increasing ``lam``. It follows the path to the
  peak of ``lam`` and then jumps to the far branch (or fails): there is no nearby
  equilibrium at a larger end displacement.
* arc-length continuation (``fe.create_arclength_solver``): ``lam`` is an unknown and each
  step has a prescribed length along the path, so it goes round both turning points.

Writes ``arclength_snapback.csv`` (the arc-length path) and ``arclength_snapback.png``
into ``examples/advance/data/``. Runs in a few seconds on a CPU:

    JAX_PLATFORMS=cpu python examples/advance/arclength_snapback.py
"""
import os

import jax
import jax.numpy as jnp
import numpy as onp

import feax as fe
from feax.flat import pbc

jax.config.update("jax_enable_x64", True)

N, LENGTH = 16, 1.0          # cells, bar length
H = LENGTH / N               # cell length
E, E0, G = 1.0, 0.1, 0.5     # Young's modulus, softening strain, shear modulus


def soft_stress(e):
    return E * e * onp.exp(-e / E0)


def exact_lam(e):
    return H * e + (N - 1) * H * soft_stress(e) / E


class Bar(fe.Problem):
    """Uniaxial strain along z; ``soft`` (one value per cell) marks the softening cell."""

    def get_energy_density(self):
        def psi(u_grad, soft):
            e = u_grad[2, 2]
            # w_soft is the integral of s(e)
            w_soft = E * E0 ** 2 * (1.0 - (1.0 + e / E0) * jnp.exp(-e / E0))
            w_lin = 0.5 * E * e * e
            # a little shear stiffness keeps the cross-sections plane
            shear = 0.5 * G * (u_grad[2, 0] ** 2 + u_grad[2, 1] ** 2)
            return jnp.where(soft > 0.5, w_soft, w_lin) + shear
        return psi


# --- mesh, boundary conditions at load factor 1, parameters ---------------------------------
zs = onp.linspace(0.0, LENGTH, N + 1)
pts = onp.array([[x, y, z] for z in zs for y in (0.0, 1.0) for x in (0.0, 1.0)])
cells = onp.array([[4 * k + 0, 4 * k + 1, 4 * k + 3, 4 * k + 2,
                    4 * k + 4, 4 * k + 5, 4 * k + 7, 4 * k + 6] for k in range(N)])
problem = Bar(fe.Mesh(pts, cells, ele_type="HEX8"), vec=3, dim=3, ele_type="HEX8")

everywhere = lambda p: jnp.ones((), bool)
top = lambda p: jnp.isclose(p[2], LENGTH)
bottom = lambda p: jnp.isclose(p[2], 0.0)
bc = fe.DirichletBCConfig([
    fe.DirichletBCSpec(location=everywhere, component="x", value=0.0),
    fe.DirichletBCSpec(location=everywhere, component="y", value=0.0),
    fe.DirichletBCSpec(location=bottom, component="z", value=0.0),
    fe.DirichletBCSpec(location=top, component="z", value=1.0),
]).create_bc(problem)            # at load factor lam the end displacement is lam * 1.0

P = pbc.prolongation_matrix_from_node_pairs(pts, [], [])     # no periodic pairs: identity
soft = jnp.zeros(N).at[0].set(1.0)                           # the cell at the fixed end
tp = fe.TracedParams(volume_vars=(soft,))

first_layer = onp.flatnonzero(onp.isclose(pts[:, 2], H)) * 3 + 2   # z dofs at z = h
soft_strain = lambda u: float(onp.asarray(u)[first_layer].mean() / H)

# --- 1. displacement control -----------------------------------------------------------------
newton = fe.create_solver(problem, bc, fe.DirectSolverOptions(), projection=P,
                          newton_options=fe.NewtonOptions(tol=1e-10, rel_tol=1e-12, max_iter=30))
load_steps = []
u = jnp.zeros(P.shape[0])
for lam in onp.linspace(0.005, 0.06, 12):
    try:
        sol = newton(tp, u, bc=bc.replace_vals(lam * bc.bc_vals))
    except Exception as err:            # e.g. Cholesky meets the indefinite tangent past the peak
        print(f"[displacement control] lam = {lam:.3f}  failed: {type(err).__name__}")
        break
    u_new = sol.dofs if hasattr(sol, "dofs") else sol
    if not onp.all(onp.isfinite(onp.asarray(u_new))):
        print(f"[displacement control] lam = {lam:.3f}  failed: no finite solution")
        break
    u = u_new
    load_steps.append((lam, soft_strain(u)))
    print(f"[displacement control] lam = {lam:.3f}  soft-cell strain = {load_steps[-1][1]:.4f}")

# --- 2. arc-length continuation --------------------------------------------------------------
arc = fe.create_arclength_solver(problem, bc, P, fe.DirectSolverOptions(),
                                 options=fe.ArcLengthOptions(tol=1e-9, max_iter=20))
state, ds = arc.init(), 0.005
path = [(0.0, 0.0, 0)]
while soft_strain(state.u) < 8.0 * E0:
    new = arc.step(tp, state, ds)
    if not new.converged:               # retry the step from the last point, shorter
        ds *= 0.5
        if ds < 1e-6:
            raise RuntimeError("the step could not be cut further")
        continue
    state = new
    path.append((state.lam, soft_strain(state.u), state.iterations))
    if state.iterations <= 4:           # easy step: lengthen the next one
        ds = min(1.5 * ds, 0.01)

path = onp.array(path)
lam, e_soft = path[:, 0], path[:, 1]
err = onp.abs(lam - exact_lam(e_soft)).max()
print(f"[arc-length] {len(path) - 1} steps, max |lam - exact| = {err:.2e}")
turn = onp.flatnonzero(onp.diff(lam) < 0.0)              # steps along which lam decreased
peak, valley = turn[0], turn[-1] + 1
print(f"[arc-length] lam peaks at {lam[peak]:.4f} (soft-cell strain {e_soft[peak]:.3f}), "
      f"falls back to {lam[valley]:.4f} (strain {e_soft[valley]:.3f}), then rises again")

# --- output ----------------------------------------------------------------------------------
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
os.makedirs(out, exist_ok=True)
onp.savetxt(os.path.join(out, "arclength_snapback.csv"),
            onp.c_[lam, e_soft, soft_stress(e_soft), path[:, 2]],
            delimiter=",", header="lam,soft_strain,force,corrector_iterations", comments="")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:
    raise SystemExit("matplotlib not installed: skipped the plot")

e = onp.linspace(0.0, 8.0 * E0, 2000)
ls = onp.array(load_steps)
fig, ax = plt.subplots(figsize=(6.4, 4.2), dpi=150)
ax.plot(exact_lam(e), soft_stress(e), color="0.6", lw=2, label="exact path")
ax.plot(lam, soft_stress(e_soft), "o", ms=4, color="#c8501e", label="arc-length steps")
ax.plot(ls[:, 0], soft_stress(ls[:, 1]), "x", ms=7, mew=2, color="k", label="displacement control")
ax.set_xlabel(r"end displacement $\lambda$")
ax.set_ylabel(r"force $s(e)$")
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(os.path.join(out, "arclength_snapback.png"))
print("wrote", out)
