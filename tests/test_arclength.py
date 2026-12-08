"""Arc-length continuation (fe.create_arclength_solver) through a snap-back.

A bar of N cells in series is pulled at its end (displacement control, load factor
lam = end displacement). One cell softens, s(e) = E e exp(-e / E0); the others are
linear elastic and unload as it softens. With enough elastic length the end
displacement decreases past the peak: the path snaps back, and load stepping in lam
cannot follow it. Analytically, with the strain e of the soft cell as parameter,

    lam(e) = h e + (N - 1) h s(e) / E,        force = s(e).
"""
import jax
import jax.numpy as jnp
import numpy as onp
import pytest

import feax as fe
from feax.flat import pbc

jax.config.update("jax_enable_x64", True)

N, LENGTH = 16, 1.0
H = LENGTH / N
E, E0, G = 1.0, 0.1, 0.5


def soft_stress(e):
    return E * e * onp.exp(-e / E0)


class Bar(fe.Problem):
    """Uniaxial strain along z; ``soft`` marks the softening cell."""

    def get_energy_density(self):
        def psi(u_grad, soft):
            e = u_grad[2, 2]
            w_soft = E * E0 ** 2 * (1.0 - (1.0 + e / E0) * jnp.exp(-e / E0))   # integral of s(e)
            w_lin = 0.5 * E * e * e
            shear = 0.5 * G * (u_grad[2, 0] ** 2 + u_grad[2, 1] ** 2)           # keeps sections plane
            return jnp.where(soft > 0.5, w_soft, w_lin) + shear
        return psi


def setup():
    zs = onp.linspace(0.0, LENGTH, N + 1)
    pts = onp.array([[x, y, z] for z in zs for y in (0.0, 1.0) for x in (0.0, 1.0)])
    cells = onp.array([[4 * k + 0, 4 * k + 1, 4 * k + 3, 4 * k + 2,
                        4 * k + 4, 4 * k + 5, 4 * k + 7, 4 * k + 6] for k in range(N)])
    problem = Bar(fe.Mesh(pts, cells, ele_type="HEX8"), vec=3, dim=3, ele_type="HEX8")
    bc = fe.DirichletBCConfig([            # the values at load factor 1
        fe.DirichletBCSpec(location=lambda p: jnp.ones((), bool), component="x", value=0.0),
        fe.DirichletBCSpec(location=lambda p: jnp.ones((), bool), component="y", value=0.0),
        fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[2], 0.0), component="z", value=0.0),
        fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[2], LENGTH), component="z", value=1.0),
    ]).create_bc(problem)
    P = pbc.prolongation_matrix_from_node_pairs(pts, [], [])          # no pairs: the identity
    soft = jnp.zeros(N).at[0].set(1.0)                                # the cell at the fixed end
    return problem, bc, P, fe.TracedParams(volume_vars=(soft,)), pts


OPTIONS = {
    "direct": (fe.DirectSolverOptions(), None),
    "gmres": (fe.KrylovSolverOptions(solver="gmres", tol=1e-12, atol=1e-14, maxiter=400), None),
}


@pytest.mark.parametrize("linear", OPTIONS)
def test_follows_the_snap_back(linear):
    problem, bc, P, tp, pts = setup()
    solver_options, preconditioner = OPTIONS[linear]
    arc = fe.create_arclength_solver(problem, bc, P, solver_options, preconditioner,
                                     options=fe.ArcLengthOptions(tol=1e-9, max_iter=20))
    top = onp.flatnonzero(onp.isclose(pts[:, 2], LENGTH)) * 3 + 2
    first_layer = onp.flatnonzero(onp.isclose(pts[:, 2], H)) * 3 + 2

    state, ds = arc.init(), 0.005
    path = []
    for _ in range(400):
        new = arc.step(tp, state, ds)
        if not new.converged:
            ds *= 0.5
            assert ds > 1e-6, "the step could not be cut further"
            continue
        state = new
        u = onp.asarray(state.u)
        e_soft = u[first_layer].mean() / H
        path.append((state.lam, e_soft))
        if new.iterations <= 4:
            ds = min(1.5 * ds, 0.01)
        if e_soft > 8.0 * E0:
            break
    lam, e_soft = onp.array(path).T
    assert e_soft[-1] > 8.0 * E0, "the path was not followed to the end"

    # every point lies on the analytic path
    exact = H * e_soft + (N - 1) * H * soft_stress(e_soft) / E
    assert onp.allclose(lam, exact, rtol=1e-6, atol=1e-9)
    # the soft cell stretches monotonically while the end displacement turns back
    assert onp.all(onp.diff(e_soft) > 0.0)
    turns = onp.flatnonzero(onp.diff(lam) < 0.0)
    assert turns.size > 0, "the end displacement never decreased: the snap-back was skipped"
    peak, valley = turns[0], turns[-1] + 1            # first local maximum, last local minimum
    assert lam[valley] < 0.9 * lam[peak]
    # and turns forward again once the soft cell has lost its stress
    assert valley < len(lam) - 1 and lam[-1] > lam[valley]
    # the turning points are where the analytic path has them
    e = onp.linspace(0.0, 8.0 * E0, 20001)
    lam_exact = H * e + (N - 1) * H * soft_stress(e) / E
    d = onp.diff(lam_exact)
    i_peak = onp.flatnonzero(d < 0.0)[0]
    i_valley = onp.flatnonzero(d < 0.0)[-1] + 1
    assert onp.isclose(lam[peak], lam_exact[i_peak], rtol=2e-2)
    assert onp.isclose(lam[valley], lam_exact[i_valley], rtol=2e-2)

    # the reaction at the pulled end is the stress of the soft cell (unit section)
    r = onp.asarray(jax.flatten_util.ravel_pytree(
        fe.assembler.get_res(problem, problem.unflatten_fn_sol_list(state.u), tp))[0])
    assert onp.isclose(r[top].sum(), soft_stress(e_soft[-1]), rtol=1e-6)


def test_load_stepping_cannot_pass_the_peak():
    """The same problem by Newton steps in lam: no equilibrium near the last one once
    lam exceeds the peak of the path."""
    problem, bc, P, tp, _ = setup()
    solver = fe.create_solver(problem, bc, fe.DirectSolverOptions(), projection=P,
                              newton_options=fe.NewtonOptions(tol=1e-10, rel_tol=1e-12, max_iter=30))
    e = onp.linspace(0.0, 5 * E0, 2001)
    lam_peak = (H * e + (N - 1) * H * soft_stress(e) / E).max()
    u = jnp.zeros(P.shape[0])
    below = solver(tp, u, bc=bc.replace_vals(0.9 * lam_peak * bc.bc_vals))
    r = onp.asarray(P.T @ solver.residual(below, tp, bc.replace_vals(0.9 * lam_peak * bc.bc_vals)))
    assert onp.linalg.norm(r) < 1e-8
    # just past the peak the nearest equilibrium is far along the path (large soft strain)
    above = solver(tp, below, bc=bc.replace_vals(1.02 * lam_peak * bc.bc_vals))
    first_layer_strain = lambda s: float(onp.asarray(s.dofs).reshape(-1, 3)[4:8, 2].mean() / H)
    assert first_layer_strain(below) < E0 < 3 * E0 < first_layer_strain(above) or \
        onp.linalg.norm(onp.asarray(P.T @ solver.residual(
            above, tp, bc.replace_vals(1.02 * lam_peak * bc.bc_vals)))) > 1e-8
