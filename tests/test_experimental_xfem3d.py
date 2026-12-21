"""feax.experimental.xfem on TET4 meshes (3D): cut tetrahedra, strong
discontinuity and the cohesive zone on the interface polygon.

Closed-form checks on boxes whose interface plane lies between mesh planes:

* **cut tetrahedra**: the sub-tetrahedra of a cut cell fill it and stay on one
  side of the plane; the interface polygon is a triangle or a quad.
* **separated bodies** (free interface ``x = X_I``): the right body translates
  rigidly with its prescribed face, the left one stays at rest (exact with a
  Heaviside enrichment).
* **cohesive bar** (``nu = 0``, interface ``z = Z_I`` across the whole
  section): uniaxial, so the opening is uniform and in equilibrium with the
  bar, ``t(δ) = E (2d − δ)``; unloading follows the secant.
"""
import jax
import jax.numpy as np
import numpy as onp
import pytest

import feax as fe
from feax.experimental.xfem import (
    CohesiveZone, ShiftedHeaviside, XFEMSpace, bilinear_tsl, xfem_problem,
    _REF_TET4, _cut_tet, _interface_polygon, _tet_volume,
)

jax.config.update("jax_enable_x64", True)

TOL = 1e-8


def _direct():
    return fe.DirectSolverOptions(solver="cudss" if fe.solvers.options.has_cudss() else "spsolve")


def _lin(p, x):
    return p[0] * (1 - x.sum()) + p[1] * x[0] + p[2] * x[1] + p[3] * x[2]


def test_cut_tet_fills_cell_and_keeps_sides():
    rng = onp.random.default_rng(0)
    for _ in range(300):
        p = rng.normal(size=4)
        subs = _cut_tet(_REF_TET4, p)
        assert abs(sum(_tet_volume(t) for t in subs) - 1 / 6) < 1e-12
        if len(subs) == 1:
            continue
        for t in subs:
            side = onp.sign(_lin(p, t.mean(axis=0)))
            assert all(side * _lin(p, x) >= -1e-12 for x in t)
        Q = _interface_polygon(p)
        assert len(Q) in (3, 4)
        assert onp.allclose([_lin(p, q) for q in Q], 0.0, atol=1e-12)


def _elastic(E):
    def material(u_grad, phi, x):
        return E * 0.5 * (u_grad + u_grad.T)                 # nu = 0
    return material


def test_separated_bodies_strong_discontinuity():
    X_I, DELTA = 0.73, 0.1
    mesh = fe.mesh.box_mesh((2.0, 1.0, 1.0), mesh_size=0.25, element_type="TET4")
    pts = onp.asarray(mesh.points)
    space = XFEMSpace(mesh, pts[:, 0] - X_I, ShiftedHeaviside(), vec=3, ele_type="TET4")
    assert space.cut_cells.any()
    problem = xfem_problem(space, _elastic(10.0))
    left = lambda p: np.isclose(p[0], 0.0, TOL)
    right = lambda p: np.isclose(p[0], 2.0, TOL)
    bc = space.create_bc(problem, fe.DirichletBCConfig([
        fe.DirichletBCSpec(location=left, component="all", value=0.0, variable_index=0),
        fe.DirichletBCSpec(location=right, component=0, value=DELTA, variable_index=0),
        fe.DirichletBCSpec(location=right, component=1, value=0.0, variable_index=0),
        fe.DirichletBCSpec(location=right, component=2, value=0.0, variable_index=0),
    ]))
    ts = fe.TracedStructure.from_problem(problem)
    solver = fe.create_solver(problem, bc, solver_options=_direct(), linear=True, traced_structure=ts)
    sol = solver(space.traced_params(), fe.zero_like_initial_guess(problem, bc), traced_structure=ts)
    u = onp.asarray(space.nodal_displacement(problem, sol))
    assert onp.allclose(u[:, 0], onp.where(pts[:, 0] > X_I, DELTA, 0.0), atol=1e-8)
    assert onp.allclose(u[:, 1:], 0.0, atol=1e-8)
    x_mid, jump = space.interface_jump(problem, sol)
    assert onp.allclose(onp.asarray(jump)[:, 0], DELTA, atol=1e-8)


def _exact_opening(cz, E, d, delta_max):
    """Uniaxial bar of length 1: strain 2d − δ in equilibrium with t(δ)."""
    f = lambda dn: float(cz.traction(np.array([dn]), np.array([delta_max]))[0]) - E * (2 * d - dn)
    lo, hi = 0.0, 2 * d
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (lo, mid) if f(lo) * f(mid) <= 0 else (mid, hi)
    return 0.5 * (lo + hi)


@pytest.mark.parametrize("n_gauss", [1, 3])
def test_cohesive_bar_exact(n_gauss):
    E, Z_I = 10.0, 0.53
    cz = CohesiveZone(bilinear_tsl, K=50.0, sigma_c=1.0, Gamma=0.05, n_gauss=n_gauss)
    mesh = fe.mesh.box_mesh(1.0, mesh_size=0.25, element_type="TET4")
    pts = onp.asarray(mesh.points)
    space = XFEMSpace(mesh, pts[:, 2] - Z_I, ShiftedHeaviside(), vec=3, ele_type="TET4", cohesive=cz)
    assert onp.isclose(space.iqw.sum(), 1.0)                   # interface area = section
    problem = xfem_problem(space, _elastic(E))
    ts = fe.TracedStructure.from_problem(problem, free_scratch=False)
    bottom = lambda p: np.isclose(p[2], 0.0, TOL)
    top = lambda p: np.isclose(p[2], 1.0, TOL)

    def make_bc(d):
        specs = []
        for loc, v in ((bottom, -d), (top, d)):
            specs += [fe.DirichletBCSpec(location=loc, component=0, value=0.0, variable_index=0),
                      fe.DirichletBCSpec(location=loc, component=1, value=0.0, variable_index=0),
                      fe.DirichletBCSpec(location=loc, component=2, value=v, variable_index=0)]
        return space.create_bc(problem, fe.DirichletBCConfig(specs))

    solver = fe.create_solver(problem, make_bc(0.0), solver_options=_direct(), linear=False,
                              newton_options=fe.NewtonOptions(tol=1e-11, rel_tol=1e-12, max_iter=60),
                              traced_params=space.traced_params(), traced_structure=ts)

    def solve(d, dm, u_prev=None):
        bc = make_bc(d)
        u0 = fe.zero_like_initial_guess(problem, bc) if u_prev is None else np.asarray(u_prev).at[bc.bc_rows].set(bc.bc_vals)
        return solver(space.traced_params(delta_max=dm), u0, bc=bc, traced_structure=ts)

    real = lambda st: onp.asarray(st["weight"]) > 0
    dm = space.zero_history()
    d1 = 0.02                                                   # past the peak (δ0 = 0.02)
    sol1 = solve(d1, dm)
    st = space.interface_state(problem, sol1, dm)
    dn1 = _exact_opening(cz, E, d1, 0.0)
    m = real(st)
    assert onp.allclose(onp.asarray(st["delta_n"])[m], dn1, atol=1e-8)
    assert onp.allclose(onp.asarray(st["delta_t"])[m], 0.0, atol=1e-6)
    assert onp.allclose(onp.asarray(st["traction"])[m], E * (2 * d1 - dn1), atol=1e-7)
    u = onp.asarray(space.nodal_displacement(problem, sol1))
    eps = 2 * d1 - dn1
    assert onp.allclose(u[:, 2], -d1 + eps * pts[:, 2] + dn1 * (pts[:, 2] > Z_I), atol=1e-8)

    # unloading with history: secant branch
    dm = space.update_history(dm, problem, sol1)
    d2 = 0.5 * d1
    sol2 = solve(d2, dm, sol1)
    st2 = space.interface_state(problem, sol2, dm)
    dn2 = _exact_opening(cz, E, d2, dn1)
    assert onp.allclose(onp.asarray(st2["delta_n"])[m], dn2, atol=1e-8)
    t_max = float(cz.traction(np.array([dn1]), np.array([dn1]))[0])
    assert onp.allclose(onp.asarray(st2["traction"])[m], t_max / dn1 * dn2, atol=1e-7)
