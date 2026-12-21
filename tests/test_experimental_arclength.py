"""feax.experimental.arclength: arc-length continuation from user residual / tangent
functions (here those of a SmoothedStrainProblem)."""

import jax
import jax.numpy as jnp
import numpy as onp
import pytest

import feax as fe
from feax.experimental.arclength import arclength_solver
from feax.experimental.smoothed_strain import (
    SmoothedStrainProblem, SmoothingOptions, smoothed_strain_problem)
from feax.flat import pbc

jax.config.update("jax_enable_x64", True)

MU, LAM, H = 1.0, 2.0, 1.2
MACRO = [(0, 0), (1, 1), (0, 1)]


def kuhn_box(nx, ny, nz, lx, ly, lz):
    xs, ys, zs = (onp.linspace(0, l, n + 1) for n, l in ((nx, lx), (ny, ly), (nz, lz)))
    X, Y, Z = onp.meshgrid(xs, ys, zs, indexing="ij")
    pts = onp.stack([X.ravel(), Y.ravel(), Z.ravel()], 1)
    idx = lambda i, j, k: (i * (ny + 1) + j) * (nz + 1) + k
    tets = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                v = [idx(i + a, j + b, k + c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
                for a, ab in ((1, 3), (1, 5), (2, 3), (2, 6), (4, 5), (4, 6)):
                    tets.append([v[0], v[a], v[ab], v[7]])
    t = onp.array(tets)
    d = pts[t[:, 1:]] - pts[t[:, :1]]
    neg = onp.linalg.det(d) < 0
    t[neg] = t[neg][:, [0, 2, 1, 3]]
    return pts, t


def svk(h, scale, vol):
    F = h + jnp.eye(3)
    E = 0.5 * (F.T @ F - jnp.eye(3))
    tr = jnp.trace(E)
    dev = E - tr / 3.0 * jnp.eye(3)
    return scale * (MU * jnp.sum(dev * dev) + 0.5 * vol * (LAM + 2 * MU / 3) * tr ** 2)


class Smoothed(SmoothedStrainProblem):
    def get_energy_density(self):
        return svk


class Plain(fe.Problem):
    def get_energy_density(self):
        return svk


@pytest.fixture(scope="module")
def setup():
    pts, cells = kuhn_box(3, 3, 3, 1.0, 1.0, H)
    cen = pts[cells].mean(1)
    phase = (onp.hypot(cen[:, 0] - 0.5, cen[:, 1] - 0.5) < 0.3).astype(onp.int64)
    pairs = []
    for ax in (0, 1):
        for s in onp.flatnonzero(onp.isclose(pts[:, ax], 1.0)):
            t = pts[s].copy()
            t[ax] = 0.0
            pairs.append((onp.flatnonzero(onp.all(onp.isclose(pts, t), 1))[0], s))
    pairs = onp.array(pairs)
    P = pbc.prolongation_matrix_from_node_pairs(pts, pairs[:, 0], pairs[:, 1], macro_strain=MACRO)
    specs = [fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[2], 0.0), component=2, value=0.0),
             fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[2], 0.0) & jnp.isclose(p[0], 1 / 3)
                                & jnp.isclose(p[1], 1 / 3), component="all", value=0.0),
             fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[2], H), component=2, value=-0.1)]
    return pts, cells, phase, P, specs


def params(phase, nodal):
    scale = jnp.asarray(onp.where(phase == 1, 20.0, 1.0))
    vol = jnp.asarray(onp.where((phase == 0) & nodal, 0.0, 1.0))
    return fe.TracedParams(volume_vars=(scale, vol))


def follow(arc, tp, ds, n):
    state = arc.init()
    states = []
    for _ in range(n):
        state = arc.step(tp, state, ds)
        assert state.converged
        states.append(state)
    return states


def test_matches_the_builtin_solver_without_smoothing(setup):
    """mode="element" is the plain TET4 energy: the hook and
    fe.create_arclength_solver follow the same path."""
    pts, cells, phase, P, specs = setup
    mesh = fe.Mesh(pts, cells, "TET4")
    tp = params(phase, False)
    opts = fe.ArcLengthOptions(tol=1e-10, max_iter=20)

    plain = Plain(mesh, vec=3, dim=3, ele_type="TET4")
    bc_p = fe.DirichletBC.from_specs(plain, specs)
    ref = follow(fe.create_arclength_solver(plain, bc_p, P, options=opts), tp, 0.05, 3)

    problem = smoothed_strain_problem(Smoothed, mesh, SmoothingOptions(mode="element"))
    bc = fe.DirichletBC.from_specs(problem, specs)
    tangent = problem.tangent_assembler(bc, projection=P)
    got = follow(arclength_solver(bc, P, problem.residual, tangent=tangent.assemble,
                                  options=opts, problem=problem), tp, 0.05, 3)
    for a, b in zip(ref, got):
        assert onp.isclose(a.lam, b.lam, rtol=1e-8)
        assert onp.allclose(onp.asarray(a.u), onp.asarray(b.u), atol=1e-9)


def test_krylov_and_direct_follow_the_same_smoothed_path(setup):
    """edge-phase + nodal volumetric strain: a GMRES solve with a (pytree) Jacobi
    preconditioner and a direct solve give the same converged points, and every
    point is in equilibrium."""
    pts, cells, phase, P, specs = setup
    mesh = fe.Mesh(pts, cells, "TET4")
    tp = params(phase, True)
    problem = smoothed_strain_problem(
        Smoothed, mesh, SmoothingOptions(mode="edge-phase", phase=phase, nodal_phases=(0,),
                                         nodal_bulk=LAM + 2 * MU / 3))
    bc = fe.DirichletBC.from_specs(problem, specs)
    tangent = problem.tangent_assembler(bc, projection=P)
    opts = fe.ArcLengthOptions(tol=1e-10, max_iter=20)

    direct = arclength_solver(bc, P, problem.residual, tangent=tangent.assemble, options=opts)

    def jacobi(K, u, traced_params):
        rows = jnp.repeat(jnp.arange(K.shape[0]), jnp.diff(K.indptr),
                          total_repeat_length=K.data.shape[0])
        diag = jnp.zeros(K.shape[0]).at[rows].add(jnp.where(rows == K.indices, K.data, 0.0))
        return jax.tree_util.Partial(lambda d, v: v / d, diag)

    krylov = arclength_solver(bc, P, problem.residual, tangent=tangent.assemble,
                              solver_options=fe.KrylovSolverOptions(solver="gmres", tol=1e-12,
                                                                    atol=1e-14, maxiter=2000),
                              preconditioner=jacobi, options=opts)
    a_states = follow(direct, tp, 0.05, 3)
    b_states = follow(krylov, tp, 0.05, 3)
    for a, b in zip(a_states, b_states):
        assert onp.isclose(a.lam, b.lam, rtol=1e-8)
        assert onp.allclose(onp.asarray(a.u), onp.asarray(b.u), atol=1e-9)
        R, q = direct.residual(tp, a.u, a.lam)
        assert float(jnp.linalg.norm(R)) <= 1e-9 * float(jnp.linalg.norm(q)) * max(a.lam, 1.0)
    assert a_states[-1].lam > a_states[0].lam > 0.0


def test_needs_one_of_tangent_and_linearize(setup):
    pts, cells, phase, P, specs = setup
    problem = smoothed_strain_problem(Smoothed, fe.Mesh(pts, cells, "TET4"),
                                      SmoothingOptions(mode="edge"))
    bc = fe.DirichletBC.from_specs(problem, specs)
    with pytest.raises(ValueError):
        arclength_solver(bc, P, problem.residual)


def test_amg_built_from_another_matrix(setup):
    """The operator is the smoothed (edge-phase + nodal) tangent; the hierarchy is
    built from the element-wise tangent, a different pattern. The macroscopic
    strains are eliminated on the operator's own split, and the Schur-GMRES solve
    is the direct one. The arc-length path with it is the direct path."""
    from feax.experimental.arclength import amg_linearizer
    from feax.solvers.schur import amg_schur_solver
    import jax.scipy.sparse.linalg as jsla

    pts, cells, phase, P, specs = setup
    mesh = fe.Mesh(pts, cells, "TET4")
    tp = params(phase, True)
    problem = smoothed_strain_problem(
        Smoothed, mesh, SmoothingOptions(mode="edge-phase", phase=phase, nodal_phases=(0,),
                                         nodal_bulk=LAM + 2 * MU / 3))
    element = smoothed_strain_problem(Smoothed, mesh, SmoothingOptions(mode="element"))
    bc = fe.DirichletBC.from_specs(problem, specs)
    tangent = problem.tangent_assembler(bc, projection=P)
    build = element.tangent_assembler(bc, projection=P)
    tp_el = params(phase, False)

    u = jnp.zeros(3 * len(pts))
    K, B = tangent.assemble(u, tp), build.assemble(u, tp_el)
    assert int(K.indptr[-1]) != int(B.indptr[-1])               # different patterns
    pre = fe.amg_from_matrix(element, bc, B, fe.AMGOptions(near_nullspace="rigid_body"),
                             projection=P, operator=K)
    assert pre.split is not None and pre.split.n_g == len(MACRO)
    assert pre.split.pattern_key == pre.split_for(K).pattern_key
    assert pre.split_for(B) is not pre.split_for(K)
    re = pre.rebuild(build.assemble(u, tp_el))
    assert re.split is pre.split and re.split_for(B) is pre.split_for(B)

    rhs = jnp.asarray(onp.random.default_rng(4).standard_normal(K.shape[0]))
    factor, solve = amg_schur_solver(jsla.gmres, dict(tol=1e-12, atol=0.0, maxiter=500, restart=50))
    x = solve(K, re, factor(K, re), rhs)
    ref = onp.linalg.solve(onp.asarray(K.todense()), onp.asarray(rhs))
    assert onp.allclose(onp.asarray(x), ref, atol=1e-8 * abs(ref).max())

    opts = fe.ArcLengthOptions(tol=1e-10, max_iter=20)
    lin = amg_linearizer(tangent.assemble, pre,
                         fe.KrylovSolverOptions(solver="gmres", tol=1e-12, atol=0.0, maxiter=500),
                         build=lambda u, _: build.assemble(u, tp_el))
    amg_states = follow(arclength_solver(bc, P, problem.residual, linearize=lin, options=opts),
                        tp, 0.05, 3)
    direct_states = follow(arclength_solver(bc, P, problem.residual, tangent=tangent.assemble,
                                            options=opts), tp, 0.05, 3)
    for a, b in zip(amg_states, direct_states):
        assert onp.isclose(a.lam, b.lam, rtol=1e-7)
        assert onp.allclose(onp.asarray(a.u), onp.asarray(b.u), atol=1e-8)

    # the macroscopic strains eliminated by one cycle inside the preconditioner
    # of one GMRES on the whole tangent: the same solution, the same path
    cyc = amg_linearizer(tangent.assemble, pre,
                         fe.KrylovSolverOptions(solver="gmres", tol=1e-12, atol=0.0, maxiter=500),
                         build=lambda u, _: build.assemble(u, tp_el), elimination="cycle")
    x = cyc(u, tp)(rhs)
    assert onp.allclose(onp.asarray(x), ref, atol=1e-8 * abs(ref).max())
    cycle_states = follow(arclength_solver(bc, P, problem.residual, linearize=cyc, options=opts),
                          tp, 0.05, 3)
    for a, b in zip(cycle_states, direct_states):
        assert onp.isclose(a.lam, b.lam, rtol=1e-7)
        assert onp.allclose(onp.asarray(a.u), onp.asarray(b.u), atol=1e-8)
    with pytest.raises(ValueError):
        amg_linearizer(tangent.assemble, pre, elimination="nope")
