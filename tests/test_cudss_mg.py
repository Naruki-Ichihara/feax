"""cuDSS multi-GPU (MG) mode through ``CUDSSOptions(devices=...)``.

The same linear-elasticity solve, and its gradient with respect to the load, on the
ordinary single-GPU path and in MG mode over two GPUs, must agree. Skipped without two
GPUs or without a feax-cudss that has MG mode.
"""

import inspect

import jax
import jax.numpy as np
import pytest

import feax as fe


def _mg_ready():
    try:
        if len(jax.devices("gpu")) < 2:
            return False
        from feax_cudss.cudss.solver import analyze
        return "devices" in inspect.signature(analyze).parameters
    except Exception:
        return False


pytestmark = [pytest.mark.cuda,
              pytest.mark.skipif(not _mg_ready(), reason="needs 2 GPUs and feax-cudss with cuDSS MG mode")]

E, NU, L = 70e3, 0.3, 20.0


class Elasticity(fe.problem.Problem):
    def get_tensor_map(self):
        def stress(u_grad, *args):
            mu, lmbda = E / (2 * (1 + NU)), E * NU / ((1 + NU) * (1 - 2 * NU))
            eps = 0.5 * (u_grad + u_grad.T)
            return lmbda * np.trace(eps) * np.eye(self.dim) + 2 * mu * eps
        return stress

    def get_surface_maps(self):
        return [lambda u, x, traction: np.array([0., 0., traction])]


def _solve_and_grad(devices):
    mesh = fe.mesh.box_mesh((L, 4, 4), mesh_size=1)
    left, right = (lambda p: np.isclose(p[0], 0.)), (lambda p: np.isclose(p[0], L))
    problem = Elasticity(mesh, vec=3, dim=3, location_fns=[right])
    bc = fe.DirichletBC.from_specs(problem, [fe.DirichletBCSpec(location=left, component="all", value=0.)])
    params = fe.TracedParams(volume_vars=(),
                             surface_vars=[(fe.TracedParams.create_uniform_surface_var(problem, 1e-2),)])
    opts = fe.DirectSolverOptions(solver="cudss", cudss_options=fe.CUDSSOptions(devices=devices))
    solver = fe.create_solver(problem, bc, solver_options=opts, linear=True, traced_params=params)
    u0 = fe.zero_like_initial_guess(problem, bc)
    u = solver(params, u0)
    g = jax.grad(lambda p: np.sum(solver(p, u0) ** 2))(params)
    return u, g.surface_vars[0][0]


def test_mg_matches_single_gpu():
    u1, g1 = _solve_and_grad(None)
    u2, g2 = _solve_and_grad((0, 1))
    assert np.max(np.abs(u2 - u1)) <= 1e-9 * np.max(np.abs(u1))
    assert np.max(np.abs(g2 - g1)) <= 1e-8 * np.max(np.abs(g1))
