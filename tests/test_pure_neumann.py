"""Scalar pure-Neumann problems: create_solver(..., nullspace="constant").

Builds on the problem set and mass-weighted gauge of PR #21 (gd193).
"""

import jax
import jax.numpy as jnp
import numpy as onp
import pytest

import feax as fe
from feax.solvers.nullspace import ConstantNullspace, component_labels, nodal_weights

jax.config.update("jax_enable_x64", True)
PI = onp.pi


class _CosPoisson(fe.Problem):
    """-k Δu = s 2π² cos(πx)cos(πy) with ∂u/∂n = 0: u = cos(πx)cos(πy).

    With conductivity k and source scale s (both volume vars) the solution
    is (s / k) cos(πx)cos(πy)."""

    def get_tensor_map(self):
        return lambda u_grad, k, s: k * u_grad

    def get_mass_map(self):
        def mass(u, x, k, s):
            f = 2.0 * PI**2 * jnp.cos(PI * x[0]) * jnp.cos(PI * x[1])
            return -s * f * jnp.ones_like(u)
        return mass


class _FluxPoisson(fe.Problem):
    """-div(k ∇u) = 0 with flux in on one face and out on another."""

    def get_tensor_map(self):
        return lambda u_grad, k: k * u_grad

    def get_surface_maps(self):
        def flux(u, x, q):
            return -q * jnp.ones_like(u)
        return [flux] * 4


def _cos_problem(n=16, ele="QUAD4"):
    mesh = fe.mesh.rectangle_mesh(Nx=n, Ny=n, domain_x=1.0, domain_y=1.0, ele_type=ele)
    problem = _CosPoisson(mesh, vec=1, dim=2, ele_type=ele)
    bc = fe.DirichletBCConfig([]).create_bc(problem)
    tp = fe.TracedParams(volume_vars=(
        fe.TracedParams.create_uniform_volume_var(problem, 1.0),
        fe.TracedParams.create_uniform_volume_var(problem, 1.0)))
    return problem, bc, tp, mesh


def _exact(points):
    return onp.cos(PI * points[:, 0]) * onp.cos(PI * points[:, 1])


def _two_piece_problem(n=6):
    """Two unit squares at x in [0,1] and [3,4]: flux +q in at the left face
    and out at the right face of each (compatible per piece)."""
    a = fe.mesh.rectangle_mesh(Nx=n, Ny=n, domain_x=1.0, domain_y=1.0, ele_type="QUAD4")
    b = fe.mesh.rectangle_mesh(Nx=n, Ny=n, domain_x=1.0, domain_y=1.0, ele_type="QUAD4")
    pts = onp.concatenate([onp.asarray(a.points), onp.asarray(b.points) + [3.0, 0.0]])
    cells = onp.concatenate([onp.asarray(a.cells), onp.asarray(b.cells) + len(a.points)])
    mesh = fe.Mesh(pts, cells, ele_type="QUAD4")
    def at(x0):
        return lambda p: jnp.isclose(p[0], x0, atol=1e-9)
    locs = [at(x0) for x0 in (0.0, 1.0, 3.0, 4.0)]
    problem = _FluxPoisson(mesh, vec=1, dim=2, ele_type="QUAD4", location_fns=locs)
    bc = fe.DirichletBCConfig([]).create_bc(problem)
    q = (1.0, -1.0, 2.0, -2.0)
    tp = fe.TracedParams(
        volume_vars=(fe.TracedParams.create_uniform_volume_var(problem, 1.0),),
        surface_vars=[(fe.TracedParams.create_uniform_surface_var(problem, qi, surface_index=i),)
                      for i, qi in enumerate(q)])
    return problem, bc, tp, mesh, q


def _weighted_mean(problem, u, mask=None):
    w = nodal_weights(problem.fes[0])
    if mask is not None:
        w = w * mask
    return float(onp.sum(w * onp.asarray(u)) / onp.sum(w))


# ---------------------------------------------------------------- helpers


def test_component_labels_and_pins():
    problem, *_ , mesh, _q = _two_piece_problem(n=3)
    labels = component_labels(problem.fes[0].cells, problem.fes[0].num_total_nodes)
    n_a = 16
    assert set(labels[:n_a]) == {0} and set(labels[n_a:]) == {1}
    null = ConstantNullspace(problem)
    assert null.num_components == 2
    assert list(null.pinned_nodes) == [0, n_a]


def test_nodal_weights_integrate_area():
    problem, *_ = _cos_problem(n=4, ele="QUAD8")
    assert onp.isclose(nodal_weights(problem.fes[0]).sum(), 1.0)


# ---------------------------------------------------------------- solves


@pytest.mark.parametrize("opts", [
    fe.DirectSolverOptions(solver="spsolve"),
    fe.KrylovSolverOptions(solver="cg", tol=1e-12, atol=1e-14, maxiter=2000),
], ids=["direct", "cg"])
def test_manufactured_solution(opts):
    problem, bc, tp, mesh = _cos_problem(n=24)
    solver = fe.create_solver(problem, bc, opts, linear=True, traced_params=tp,
                              nullspace="constant", return_solution=False)
    u = onp.asarray(solver(tp, jnp.zeros(problem.num_total_dofs_all_vars)))
    assert abs(_weighted_mean(problem, u)) < 1e-12
    ue = _exact(onp.asarray(mesh.points))
    ue = ue - _weighted_mean(problem, ue)
    assert onp.max(onp.abs(u - ue)) < 5e-3


def test_second_order_converges_faster():
    errs = {}
    for ele in ("QUAD4", "QUAD9"):
        problem, bc, tp, mesh = _cos_problem(n=8, ele=ele)
        solver = fe.create_solver(problem, bc, fe.DirectSolverOptions(solver="spsolve"),
                                  linear=True, traced_params=tp, nullspace="constant",
                                  return_solution=False)
        u = onp.asarray(solver(tp))
        ue = _exact(onp.asarray(mesh.points))
        errs[ele] = onp.max(onp.abs(u - (ue - _weighted_mean(problem, ue))))
    assert errs["QUAD9"] < 0.01 * errs["QUAD4"]


def test_newton_path_matches_linear():
    problem, bc, tp, _ = _cos_problem(n=10)
    lin = fe.create_solver(problem, bc, fe.DirectSolverOptions(solver="spsolve"), linear=True,
                           traced_params=tp, nullspace="constant", return_solution=False)
    newton = fe.create_solver(problem, bc, fe.DirectSolverOptions(solver="spsolve"),
                              traced_params=tp, nullspace="constant", return_solution=False)
    u0 = jnp.zeros(problem.num_total_dofs_all_vars)
    onp.testing.assert_allclose(newton(tp, u0), lin(tp), atol=1e-10)


def test_two_pieces_each_zero_mean():
    problem, bc, tp, mesh, q = _two_piece_problem(n=6)
    solver = fe.create_solver(problem, bc, fe.DirectSolverOptions(solver="spsolve"),
                              linear=True, traced_params=tp, nullspace="constant")
    sol = solver(tp)
    u = onp.asarray(sol.dofs)
    x = onp.asarray(mesh.points)[:, 0]
    for left, qi in ((x < 2.0, q[0]), (x > 2.0, q[2])):
        assert abs(_weighted_mean(problem, u, left.astype(float))) < 1e-12
        # 1D flow: u = -qi (x - x_mid), slope -qi with k = 1 (inflow +qi on the left)
        xs = x[left]
        slope = onp.polyfit(xs, u[left], 1)[0]
        assert onp.isclose(abs(slope), abs(qi), rtol=1e-8)


# ---------------------------------------------------------------- AD


def test_gradient_matches_finite_difference():
    problem, bc, tp, mesh = _cos_problem(n=8)
    solver = fe.create_solver(problem, bc, fe.DirectSolverOptions(solver="spsolve"),
                              linear=True, traced_params=tp, nullspace="constant",
                              return_solution=False)
    target = jnp.asarray(onp.asarray(mesh.points)[:, 0])

    def loss(k, s):
        p = fe.TracedParams(volume_vars=(tp.volume_vars[0] * k, tp.volume_vars[1] * s))
        return jnp.sum((solver(p) - target) ** 2)

    g = jax.grad(loss, argnums=(0, 1))(1.3, 0.7)
    h = 1e-6
    fd = ((loss(1.3 + h, 0.7) - loss(1.3 - h, 0.7)) / (2 * h),
          (loss(1.3, 0.7 + h) - loss(1.3, 0.7 - h)) / (2 * h))
    onp.testing.assert_allclose(g, fd, rtol=1e-5)


def test_gradient_cg_matches_direct():
    problem, bc, tp, _ = _cos_problem(n=8)
    mk = lambda o: fe.create_solver(problem, bc, o, linear=True, traced_params=tp,
                                    nullspace="constant", return_solution=False)
    direct = mk(fe.DirectSolverOptions(solver="spsolve"))
    cg = mk(fe.KrylovSolverOptions(solver="cg", tol=1e-12, atol=1e-14, maxiter=2000))
    u0 = jnp.zeros(problem.num_total_dofs_all_vars)

    def loss(solve, s):
        p = fe.TracedParams(volume_vars=(tp.volume_vars[0], tp.volume_vars[1] * s))
        u = solve(p, u0)
        x = jnp.asarray(problem.fes[0].points)
        return jnp.sum(jnp.exp(x[:, 0] + 2 * x[:, 1]) * u ** 3)

    onp.testing.assert_allclose(jax.grad(lambda s: loss(cg, s))(0.8),
                                jax.grad(lambda s: loss(direct, s))(0.8), rtol=1e-6)


# ---------------------------------------------------------------- jit / vmap


def test_jit_and_vmap():
    problem, bc, tp, _ = _cos_problem(n=8)
    solver = fe.create_solver(problem, bc, fe.DirectSolverOptions(solver="spsolve"),
                              linear=True, traced_params=tp, nullspace="constant",
                              return_solution=False)
    one = solver(tp)
    s = jnp.array([0.5, 1.0, 2.0])

    @jax.jit
    def batch(s):
        return jax.vmap(lambda si: solver(fe.TracedParams(
            volume_vars=(tp.volume_vars[0], tp.volume_vars[1] * si))))(s)

    U = batch(s)
    onp.testing.assert_allclose(U, s[:, None] * one[None], atol=1e-10)


def test_feax_vmap_lhs_batch_is_gauged():
    problem, bc, tp, _ = _cos_problem(n=8)
    solver = fe.create_solver(problem, bc,
                              fe.KrylovSolverOptions(solver="cg", tol=1e-12, atol=1e-14, maxiter=2000),
                              linear=True, traced_params=tp, nullspace="constant",
                              return_solution=False)
    k = jnp.array([1.0, 2.0, 4.0])
    tpb = fe.TracedParams(volume_vars=(k[:, None, None] * tp.volume_vars[0][None],
                                       jnp.broadcast_to(tp.volume_vars[1], (3,) + tp.volume_vars[1].shape)))
    batched = fe.vmap(solver, in_axes=fe.TracedParams(volume_vars=(0, 0)))
    U = onp.asarray(batched(tpb))
    one = onp.asarray(solver(tp, jnp.zeros(problem.num_total_dofs_all_vars)))
    for ki, row in zip(onp.asarray(k), U):  # u scales as 1/k
        assert abs(_weighted_mean(problem, row)) < 1e-12
        onp.testing.assert_allclose(row, one / ki, atol=1e-8)


# ---------------------------------------------------------------- contract


def test_rejects_dirichlet_and_vector_and_bc_override():
    problem, bc, tp, _ = _cos_problem(n=4)
    left = fe.DirichletBCConfig([fe.DirichletBCSpec(lambda p: jnp.isclose(p[0], 0.0), 0, 0.0)])
    with pytest.raises(ValueError, match="pure-Neumann"):
        fe.create_solver(problem, left.create_bc(problem), linear=True, nullspace="constant")
    with pytest.raises(ValueError, match="nullspace must be"):
        fe.create_solver(problem, bc, linear=True, nullspace="rigid")

    class _Elastic(fe.Problem):
        def get_tensor_map(self):
            return lambda g, *a: g

    mesh = fe.mesh.rectangle_mesh(Nx=2, Ny=2, ele_type="QUAD4")
    vp = _Elastic(mesh, vec=2, dim=2, ele_type="QUAD4")
    with pytest.raises(ValueError, match="scalar"):
        fe.create_solver(vp, fe.DirichletBCConfig([]).create_bc(vp), linear=True,
                         nullspace="constant")

    solver = fe.create_solver(problem, bc, fe.DirectSolverOptions(solver="spsolve"),
                              linear=True, traced_params=tp, nullspace="constant")
    with pytest.raises(ValueError, match="bc="):
        solver(tp, bc=bc)
