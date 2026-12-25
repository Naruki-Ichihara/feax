"""A linear solve with bc= (or a stale initial guess) must lift the new Dirichlet values
into the interior, on a mesh that has free interior nodes."""
import jax
import jax.numpy as np
import pytest

import feax as fe

jax.config.update("jax_enable_x64", True)

mesh = fe.mesh.rectangle_mesh(Nx=6, Ny=3, domain_x=3.0, domain_y=1.0)


class Elastic(fe.Problem):
    def get_tensor_map(self):
        def stress(g):
            eps = 0.5 * (g + g.T)
            return 2.0 * eps + np.trace(eps) * np.eye(2)
        return stress


problem = Elastic(mesh, vec=2, dim=2, ele_type="QUAD4")
left = lambda p: np.isclose(p[0], 0.0, atol=1e-6)
right = lambda p: np.isclose(p[0], 3.0, atol=1e-6)


def make_bc(value):
    return fe.DirichletBCConfig([
        fe.DirichletBCSpec(location=left, component="all", value=0.0),
        fe.DirichletBCSpec(location=right, component="x", value=value),
    ]).create_bc(problem)


bc0, bc1 = make_bc(0.0), make_bc(0.3)
tp = fe.TracedParams(volume_vars=())
OPTIONS = {"direct": fe.DirectSolverOptions(), "cg": fe.KrylovSolverOptions(solver="cg")}


def reference(opts):
    s = fe.create_solver(problem, bc1, solver_options=opts, linear=True, traced_params=tp)
    return s(tp, fe.zero_like_initial_guess(problem, bc1))


@pytest.mark.parametrize("name", list(OPTIONS))
def test_bc_override_matches_a_solver_built_with_that_bc(name):
    opts = OPTIONS[name]
    ref = reference(opts)
    s = fe.create_solver(problem, bc0, solver_options=opts, linear=True, traced_params=tp)
    assert float(np.abs(ref).max()) == pytest.approx(0.3)
    for sol in (s(tp, bc=bc1), s(tp, fe.zero_like_initial_guess(problem, bc0), bc=bc1)):
        assert np.allclose(sol, ref, atol=1e-8)
    batched = jax.vmap(lambda v: s(tp, bc=bc0.replace_vals(v)))(np.stack([bc0.bc_vals, bc1.bc_vals]))
    assert np.allclose(batched[0], 0.0, atol=1e-12)
    assert np.allclose(batched[1], ref, atol=1e-8)


def test_gradient_with_respect_to_the_prescribed_values():
    s = fe.create_solver(problem, bc0, solver_options=fe.DirectSolverOptions(), linear=True,
                         traced_params=tp)
    interior = int(np.argmin(np.abs(mesh.points[:, 0] - 1.5) + np.abs(mesh.points[:, 1] - 0.5)))
    f = lambda d: s(tp, bc=bc0.replace_vals(bc0.bc_vals * 0 + np.where(
        np.isin(bc0.bc_rows, bc1.bc_rows[bc1.bc_vals != 0]), d, 0.0)))[2 * interior]
    g = jax.grad(f)(0.3)
    h = 1e-4
    fd = (f(0.3 + h) - f(0.3 - h)) / (2 * h)
    assert float(g) > 0.1
    assert float(g) == pytest.approx(float(fd), rel=1e-6)
