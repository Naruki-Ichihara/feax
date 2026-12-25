"""extra_state: a runtime state for extra_residual_fn.

A state read from a closure is baked into the first compilation of the
assembled (direct) path; passed as ``solver(..., extra_state=...)`` it reaches
every solve. Checked on both the assembled (direct) and the hybrid (Krylov)
Newton paths, with the old one-argument form and the adjoint.
"""

import jax
import jax.numpy as np
import numpy as onp
import pytest

jax.config.update("jax_enable_x64", True)

import feax as fe

MESH = fe.mesh.rectangle_mesh(8, 2, 4.0, 1.0)
TIP = int(onp.argmax(onp.asarray(MESH.points[:, 0] + MESH.points[:, 1])))


class LE(fe.Problem):
    def get_tensor_map(self):
        def stress(g, E):
            e = 0.5 * (g + g.T)
            return E * (0.5 * np.trace(e) * np.eye(2) + e)
        return stress


PROBLEM = LE(MESH, vec=2, dim=2, ele_type="QUAD4")
BC = fe.DirichletBCConfig([fe.DirichletBCSpec(
    location=lambda p: np.isclose(p[0], 0.0), component="all", value=0.0)]).create_bc(PROBLEM)
TS = fe.TracedStructure.from_problem(PROBLEM, free_scratch=False)
TP = fe.TracedParams(volume_vars=(fe.TracedParams.create_cell_var(PROBLEM, 200.0),))


def tip_load(u, state):
    """A point load at the tip, scaled by the state (an external force)."""
    return np.zeros_like(u).at[2 * TIP].add(-state["f"])


OPTIONS = {
    "direct": lambda: fe.DirectSolverOptions(solver="spsolve"),
    "krylov": lambda: fe.KrylovSolverOptions(solver="gmres", tol=1e-12, atol=1e-14),
}


def make(kind, **kw):
    return fe.create_solver(PROBLEM, BC, solver_options=OPTIONS[kind](),
                            newton_options=fe.NewtonOptions(tol=1e-10),
                            traced_structure=TS, **kw)


def tip_ux(solver, tp=TP, **kw):
    u = solver(tp, fe.zero_like_initial_guess(PROBLEM, BC), traced_structure=TS, **kw)
    return u.dofs[2 * TIP] if hasattr(u, "dofs") else u[2 * TIP]


@pytest.mark.parametrize("kind", ["direct", "krylov"])
def test_state_reaches_every_solve(kind):
    s = make(kind, extra_residual_fn=tip_load, extra_state={"f": np.array(1.0)})
    u1 = float(tip_ux(s, extra_state={"f": np.array(1.0)}))
    u2 = float(tip_ux(s, extra_state={"f": np.array(2.0)}))
    u0 = float(tip_ux(s))                                    # the sample
    assert u1 > 0
    assert u2 == pytest.approx(2 * u1, rel=1e-8)
    assert u0 == pytest.approx(u1, rel=1e-12)


@pytest.mark.parametrize("kind", ["direct", "krylov"])
def test_one_argument_form_unchanged(kind):
    s1 = make(kind, extra_residual_fn=lambda u: tip_load(u, {"f": 1.0}))
    s2 = make(kind, extra_residual_fn=tip_load, extra_state={"f": np.array(1.0)})
    assert float(tip_ux(s1)) == pytest.approx(float(tip_ux(s2)), rel=1e-10)


def test_misuse_is_rejected():
    with pytest.raises(ValueError, match="extra_state"):
        make("direct", extra_state={"f": 1.0})
    s = make("direct", extra_residual_fn=lambda u: tip_load(u, {"f": 1.0}))
    with pytest.raises(ValueError, match="extra_state"):
        tip_ux(s, extra_state={"f": np.array(2.0)})


@pytest.mark.parametrize("kind", ["direct", "krylov"])
def test_gradient_with_state_matches_finite_differences(kind):
    s = make(kind, extra_residual_fn=tip_load, extra_state={"f": np.array(1.0)})
    st = {"f": np.array(3.0)}

    def J(E):
        tp = fe.TracedParams(volume_vars=(E,))
        return tip_ux(s, tp=tp, extra_state=st)

    E0 = TP.volume_vars[0]
    g = jax.grad(J)(E0)
    v = np.asarray(onp.random.default_rng(1).normal(size=E0.shape))
    h = 1e-3
    fd = (J(E0 + h * v) - J(E0 - h * v)) / (2 * h)
    assert float(np.vdot(g, v)) == pytest.approx(float(fd), rel=1e-5)


# --- line_search=False: full steps for a non-exact (secant) tangent -----------

def _tip_spring(secant):
    """A cubic spring at the tip, k u^3; ``secant`` holds k u^2 fixed in the
    derivative, so the tangent is k u^2 instead of 3 k u^2."""
    hold = jax.lax.stop_gradient if secant else (lambda x: x)

    def res(u):
        ux = u[2 * TIP]
        return np.zeros_like(u).at[2 * TIP].add(hold(5e3 * ux**2) * ux - 1.0)
    return res


@pytest.mark.parametrize("kind", ["direct", "krylov"])
def test_full_steps_reach_the_same_solution_with_a_secant_tangent(kind):
    exact = make(kind, extra_residual_fn=_tip_spring(False))
    secant = fe.create_solver(PROBLEM, BC, solver_options=OPTIONS[kind](),
                              newton_options=fe.NewtonOptions(tol=1e-10, max_iter=200,
                                                              line_search=False),
                              extra_residual_fn=_tip_spring(True), traced_structure=TS)
    ue, us = float(tip_ux(exact)), float(tip_ux(secant))
    assert abs(ue) > 1e-3                 # the spring is engaged
    assert us == pytest.approx(ue, rel=1e-8)


def test_line_search_defaults_on():
    assert fe.NewtonOptions().line_search is True
