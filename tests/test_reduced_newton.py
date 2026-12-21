"""Reduced (projection=) solvers: periodic node pairs with free macroscopic strains
(feax.flat.pbc.prolongation_matrix_from_node_pairs) and Newton in the reduced space
(create_solver(projection=..., newton_options=...))."""
import jax
import jax.numpy as jnp
import numpy as onp
import pytest

import feax as fe
from feax.flat import pbc

jax.config.update("jax_enable_x64", True)

N = (4, 3, 5)                      # cells
L = (1.0, 0.75, 1.25)
E0, NU = 100.0, 0.3
MACRO = [(0, 0), (1, 1), (0, 1)]   # Exx, Eyy, Exy free: the cell may expand sideways


def box():
    """Structured HEX8 box, its x / y periodic node pairs and useful node sets."""
    xs, ys, zs = (onp.linspace(0.0, l, n + 1) for l, n in zip(L, N))
    Z, Y, X = onp.meshgrid(zs, ys, xs, indexing="ij")
    pts = onp.stack([X.ravel(), Y.ravel(), Z.ravel()], axis=-1)
    nx, ny, nz = N

    def nid(i, j, k):
        return k * (nx + 1) * (ny + 1) + j * (nx + 1) + i
    cells = onp.array([[nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
                        nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)]
                       for k in range(nz) for j in range(ny) for i in range(nx)])
    master, slave = [], []
    for k in range(nz + 1):
        for j in range(ny + 1):                      # x sides
            master.append(nid(0, j, k)); slave.append(nid(nx, j, k))
        for i in range(nx + 1):                      # y sides
            master.append(nid(i, 0, k)); slave.append(nid(i, ny, k))
    return fe.Mesh(pts, cells, ele_type="HEX8"), pts, onp.array(master), onp.array(slave)


class Linear(fe.Problem):
    def get_tensor_map(self):
        def stress(u_grad, E):
            mu, lam = E / (2 * (1 + NU)), E * NU / ((1 + NU) * (1 - 2 * NU))
            eps = 0.5 * (u_grad + u_grad.T)
            return lam * jnp.trace(eps) * jnp.eye(3) + 2 * mu * eps
        return stress


class NeoHookean(fe.Problem):
    def get_energy_density(self):
        def psi(u_grad, E):
            mu, kappa = E / (2 * (1 + NU)), E / (3 * (1 - 2 * NU))
            F = u_grad + jnp.eye(3)
            J = jnp.linalg.det(F)
            return 0.5 * mu * (J ** (-2.0 / 3.0) * jnp.sum(F * F) - 3.0) + 0.5 * kappa * (J - 1.0) ** 2
        return psi


def setup(problem_cls, strain):
    """Compression along z between frictionless platens; sides periodic and free."""
    mesh, pts, master, slave = box()
    problem = problem_cls(mesh, vec=3, dim=3, ele_type="HEX8")
    interior = onp.array([L[0] * 2 / N[0], L[1] * 1 / N[1], 0.0])     # a bottom node off the sides
    bc = fe.DirichletBCConfig([
        fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[2], 0.0), component="z", value=0.0),
        fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[2], L[2]), component="z", value=-strain * L[2]),
        fe.DirichletBCSpec(location=lambda p: jnp.all(jnp.isclose(p, interior)), component="x", value=0.0),
        fe.DirichletBCSpec(location=lambda p: jnp.all(jnp.isclose(p, interior)), component="y", value=0.0),
    ]).create_bc(problem)
    P = pbc.prolongation_matrix_from_node_pairs(pts, master, slave, macro_strain=MACRO)
    tp = fe.TracedParams(volume_vars=(jnp.full(problem.num_cells, E0),))
    return problem, bc, P, tp, pts, interior


def affine_guess(pts, strain, scale=1.0):
    """Confined compression u = (0, 0, -strain z), times ``scale``."""
    u = onp.zeros_like(pts)
    u[:, 2] = -scale * strain * pts[:, 2]
    return jnp.asarray(u.ravel())


def test_prolongation_structure():
    _, pts, master, slave = box()
    n = len(pts)
    plain = pbc.prolongation_matrix_from_node_pairs(pts, master, slave)
    n_classes = (N[0] * N[1]) * (N[2] + 1)            # x and y wrap around
    assert plain.shape == (3 * n, 3 * n_classes)
    with_macro = pbc.prolongation_matrix_from_node_pairs(pts, master, slave, macro_strain=MACRO)
    assert with_macro.shape == (3 * n, 3 * n_classes + 3)

    # u = P x for nodal dofs of an x-, y-periodic field plus the macroscopic strains
    rng = onp.random.default_rng(0)
    x = rng.standard_normal(with_macro.shape[1])
    exx, eyy, exy = x[-3:]
    u = onp.asarray(with_macro @ jnp.asarray(x)).reshape(n, 3)
    d = pts[slave] - pts[master]
    jump = u[slave] - u[master]
    assert onp.allclose(jump[:, 0], exx * d[:, 0] + exy * d[:, 1])
    assert onp.allclose(jump[:, 1], exy * d[:, 0] + eyy * d[:, 1])
    assert onp.allclose(jump[:, 2], 0.0)

    with pytest.raises(ValueError):
        pbc.prolongation_matrix_from_node_pairs(pts, master, slave, macro_strain=[(0, 0), (0, 0)])


def test_free_macro_strain_gives_uniaxial_stress():
    """Linear, homogeneous: free lateral strains turn confined compression into
    uniaxial stress, u = (-nu e x, -nu e y, e z) with e = -strain."""
    strain = 1e-3
    problem, bc, P, tp, pts, interior = setup(Linear, strain)
    solver = fe.create_solver(problem, bc, fe.DirectSolverOptions(), linear=True, projection=P)
    u = onp.asarray(solver(tp, fe.zero_like_initial_guess(problem, bc)).dofs).reshape(-1, 3)
    exact = onp.stack([NU * strain * (pts[:, 0] - interior[0]),
                       NU * strain * (pts[:, 1] - interior[1]),
                       -strain * pts[:, 2]], axis=-1)
    assert onp.allclose(u, exact, atol=1e-10)


def neo_hookean_reference(strain):
    """Uniaxial compression of the homogeneous neo-Hookean block without periodicity:
    the same homogeneous deformation, from feax's standard Newton solver."""
    mesh, pts, _, _ = box()
    problem = NeoHookean(mesh, vec=3, dim=3, ele_type="HEX8")
    interior = onp.array([L[0] * 2 / N[0], L[1] * 1 / N[1], 0.0])
    edge_x = onp.array([L[0] * 3 / N[0], L[1] * 1 / N[1], 0.0])       # removes the rotation about z
    bc = fe.DirichletBCConfig([
        fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[2], 0.0), component="z", value=0.0),
        fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[2], L[2]), component="z", value=-strain * L[2]),
        fe.DirichletBCSpec(location=lambda p: jnp.all(jnp.isclose(p, interior)), component="x", value=0.0),
        fe.DirichletBCSpec(location=lambda p: jnp.all(jnp.isclose(p, interior)), component="y", value=0.0),
        fe.DirichletBCSpec(location=lambda p: jnp.all(jnp.isclose(p, edge_x)), component="y", value=0.0),
    ]).create_bc(problem)
    tp = fe.TracedParams(volume_vars=(jnp.full(problem.num_cells, E0),))
    solver = fe.create_solver(problem, bc, fe.DirectSolverOptions(), linear=False,
                              newton_options=fe.NewtonOptions(tol=1e-11, rel_tol=1e-14),
                              traced_params=tp)
    return onp.asarray(solver(tp, affine_guess(pts, strain)).dofs).reshape(-1, 3)


NEWTON = fe.NewtonOptions(tol=1e-11, rel_tol=1e-14, max_iter=30)
PATHS = {
    "krylov (matrix-free, traced loop)": fe.KrylovSolverOptions(solver="cg", tol=1e-13, atol=1e-14, maxiter=5000),
    "direct (assembled, host loop)": fe.DirectSolverOptions(),
}


@pytest.mark.parametrize("path", PATHS)
def test_reduced_newton(path):
    strain = 0.2                                     # large enough to be clearly nonlinear
    problem, bc, P, tp, pts, _ = setup(NeoHookean, strain)
    u0 = affine_guess(pts, strain, scale=0.5)        # does not meet the Dirichlet values

    one_step = fe.create_solver(problem, bc, PATHS[path], projection=P)
    newton = fe.create_solver(problem, bc, PATHS[path], projection=P, newton_options=NEWTON)
    assert one_step.linear and not newton.linear

    u = newton(tp, u0)
    r = onp.asarray(P.T @ newton.residual(u, tp))
    assert onp.linalg.norm(r) < 1e-9

    ref = neo_hookean_reference(strain)
    assert onp.allclose(onp.asarray(u.dofs).reshape(-1, 3), ref, atol=1e-8)
    # one linear solve from the confined state is not the answer: the problem is nonlinear
    u1 = one_step(tp, affine_guess(pts, strain))
    assert onp.abs(onp.asarray(u1.dofs).reshape(-1, 3) - ref).max() > 1e-4


def test_reduced_newton_gradient():
    """Adjoint at the converged state against central differences."""
    strain = 0.15
    problem, bc, P, tp, pts, _ = setup(NeoHookean, strain)
    solver = fe.create_solver(problem, bc, PATHS["krylov (matrix-free, traced loop)"],
                              projection=P, newton_options=NEWTON)
    u0 = affine_guess(pts, strain)
    w = jnp.asarray(onp.random.default_rng(1).standard_normal(3 * len(pts)))

    def loss(E):
        return jnp.sum(w * solver(fe.TracedParams(volume_vars=(E,)), u0).dofs)

    E = jnp.asarray(onp.random.default_rng(2).uniform(60.0, 140.0, problem.num_cells))
    g = jax.grad(loss)(E)
    v = onp.random.default_rng(3).standard_normal(E.shape)
    v /= onp.linalg.norm(v)
    h = 1e-4
    fd = (loss(E + h * v) - loss(E - h * v)) / (2 * h)
    assert onp.isclose(float(g @ v), float(fd), rtol=1e-6)

    assert onp.isfinite(float(jax.jit(loss)(E)))     # the traced loop compiles


def test_product_assembly_matches_probing(monkeypatch):
    """The reduced operator from the assembled J (wide patterns) and from colored
    probing (narrow ones) are the same matrix, and give the same solve."""
    import feax.asd as asd
    from feax.assembler import create_matfree_res_J_parametric

    strain = 0.1
    problem, bc, P, tp, pts, _ = setup(NeoHookean, strain)
    u = affine_guess(pts, strain)
    _, J_mv = create_matfree_res_J_parametric(problem, symmetric=True)(u, tp, bc, None)
    matvec = lambda v: P.T @ J_mv(P @ v)

    probed = asd.reduced_assembler(P, problem)(matvec, u, tp, bc)
    monkeypatch.setattr(asd, "PROBE_MAX_ROW_NNZ", 0)          # force the triple product
    assemble = asd.reduced_assembler(P, problem)
    product = assemble(matvec, u, tp, bc)
    traced = jax.jit(lambda u: assemble(matvec, u, tp, bc))(u)     # the product traces
    assert onp.allclose(onp.asarray(traced.data), onp.asarray(product.data))
    assert onp.array_equal(onp.asarray(probed.indices), onp.asarray(product.indices))
    scale = onp.abs(onp.asarray(probed.data)).max()
    assert onp.allclose(onp.asarray(probed.data), onp.asarray(product.data), atol=1e-10 * scale)

    solver = fe.create_solver(problem, bc, fe.DirectSolverOptions(), projection=P,
                              newton_options=NEWTON)
    ref = neo_hookean_reference(strain)
    assert onp.allclose(onp.asarray(solver(tp, u).dofs).reshape(-1, 3), ref, atol=1e-8)


def test_galerkin_slot_map_matches_scipy():
    """The fixed gather/segment-sum map gives PᵀJP exactly, with narrow slots and
    wide ones (dense columns of P, summed by the scan), and runs under jit."""
    import scipy.sparse as sp
    from jax.experimental.sparse import BCOO
    import feax.asd as asd

    rng = onp.random.default_rng(0)
    n, m = 80, 50
    J = sp.random(n, n, density=0.08, random_state=1, format="csr") + sp.eye(n)
    J.sort_indices()
    Pd = sp.random(n, m, density=0.03, random_state=2).tolil()
    Pd[:, [3, 41]] = rng.standard_normal((n, 2))          # two dense (macro-strain-like) columns
    Pd = Pd.tocoo()
    P = BCOO((jnp.asarray(Pd.data), jnp.asarray(onp.stack([Pd.row, Pd.col], 1))), shape=(n, m))
    maps = asd.galerkin_slot_map(P, J.indptr, J.indices)
    assert maps["w_dst"].size > 0 and maps["n_slot"].size > 0
    K = jax.jit(lambda d: asd.galerkin_apply(d, maps))(jnp.asarray(J.data))
    ref = (Pd.T.tocsr() @ J @ Pd.tocsr()).toarray()
    got = sp.csr_matrix((onp.asarray(K.data), onp.asarray(K.indices), onp.asarray(K.indptr)),
                        shape=K.shape).toarray()
    assert onp.allclose(got, ref, atol=1e-12 * abs(ref).max())


@pytest.mark.parametrize("withrho", [False, True])
def test_arclength_with_amg_on_the_periodic_block(monkeypatch, withrho):
    """The solver set-up of a large periodic run, in small: arc-length continuation on
    the reduced space with free macroscopic strains, GMRES preconditioned by AMG rebuilt
    from the reduced operator, that operator formed from the assembled tangent. Every
    converged point is the Newton solution at its load factor."""
    import feax.asd as asd
    monkeypatch.setattr(asd, "PROBE_MAX_ROW_NNZ", 0)          # as for a wide pattern

    problem, bc, P, tp, pts, _ = setup(NeoHookean, strain=1.0)   # bc: the values at load factor 1
    gmres = fe.KrylovSolverOptions(solver="gmres", tol=1e-12, atol=1e-14, maxiter=300)
    options = (fe.AMGOptions(near_nullspace="rigid_body") if not withrho else
               fe.AMGOptions(near_nullspace="rigid_body", smoother_omega=4.0 / 3.0,
                             smoother_withrho=True))
    amg = fe.amg(problem, bc.replace_vals(0.0 * bc.bc_vals), tp, options, projection=P)
    # the macroscopic strains are split off: the hierarchy is built on the nodal block
    assert amg.split is not None and amg.split.n_g == len(MACRO)
    assert amg.hierarchy.levels[0].A.shape[0] == P.shape[1] - len(MACRO)
    arc = fe.create_arclength_solver(problem, bc, P, gmres, amg,
                                     options=fe.ArcLengthOptions(tol=1e-10, max_iter=20))
    newton = fe.create_solver(problem, bc, fe.DirectSolverOptions(), projection=P,
                              newton_options=NEWTON)

    state = arc.init()
    ds = 0.05 * onp.sqrt(2.0) * arc.step(tp, state, 1e-9).psi   # about 0.05 in load factor
    for _ in range(4):
        new = arc.step(tp, state, ds)
        assert new.converged
        state = new
        ref = newton(tp, state.u, bc=bc.replace_vals(state.lam * bc.bc_vals))
        assert onp.allclose(onp.asarray(state.u), onp.asarray(ref.dofs), atol=1e-8)
    assert 0.15 < state.lam < 0.25                               # four steps of about 0.05


def test_block_split_solves_like_the_whole_operator():
    """Block elimination of a few dense rows/columns (feax.solvers.schur) gives the
    solution of the whole system, and the nodal block keeps the sparse pattern."""
    import scipy.sparse as sp
    from feax.csr import CSRMatrix
    from feax.solvers.schur import BlockSplit

    rng = onp.random.default_rng(0)
    n, g = 60, onp.array([7, 31, 59])
    A = sp.random(n, n, density=0.05, random_state=1) + sp.eye(n) * 0.0
    A = A + A.T
    A = A.tolil()
    A[g, :] = rng.standard_normal((len(g), n))           # dense global rows ...
    A[:, g] = A[g, :].T.toarray()                         # ... and columns, symmetric
    A = (A + sp.eye(n) * (abs(A).sum(1).max() + 1.0)).tocsr()   # diagonally dominant: SPD
    A.sort_indices()
    K = CSRMatrix(jnp.asarray(A.data), jnp.asarray(A.indptr), jnp.asarray(A.indices), A.shape)
    split = BlockSplit.from_operator(K, g)
    Kpp, Kpg, Kgp, Kgg = split.split(K)
    p = onp.setdiff1d(onp.arange(n), g)
    dense = A.toarray()
    assert onp.allclose(onp.asarray(Kpg), dense[onp.ix_(p, g)])
    assert onp.allclose(onp.asarray(Kgg), dense[onp.ix_(g, g)])
    Kpp_dense = sp.csr_matrix((onp.asarray(Kpp.data), onp.asarray(Kpp.indices),
                               onp.asarray(Kpp.indptr)), shape=Kpp.shape).toarray()
    assert onp.allclose(Kpp_dense, dense[onp.ix_(p, p)])

    solve_pp = lambda b: jnp.linalg.solve(jnp.asarray(Kpp_dense), b)
    state = split.factor(K, solve_pp)
    r = jnp.asarray(rng.standard_normal(n))
    x = split.solve(state, solve_pp, r)
    assert onp.allclose(onp.asarray(x), onp.linalg.solve(dense, onp.asarray(r)), atol=1e-10)


def test_amg_rebuild_keeps_the_jit_cache_key():
    """A rebuilt hierarchy (new values, same pattern) has the same pytree structure as
    the first, so a jitted solve that takes it as an argument is not recompiled. With
    the spectral-radius damping that used to differ per rebuild (amjax keeps omega/rho
    in the static metadata)."""
    problem, bc, P, tp, pts, _ = setup(NeoHookean, strain=1.0)
    bc0 = bc.replace_vals(0.0 * bc.bc_vals)
    amg = fe.amg(problem, bc0, tp, fe.AMGOptions(near_nullspace="rigid_body", smoother_omega=4.0 / 3.0,
                                                  smoother_withrho=True), projection=P)
    import feax.asd as asd
    from feax.assembler import create_matfree_res_J_parametric
    assemble = asd.reduced_assembler(P, problem)
    mf = create_matfree_res_J_parametric(problem, symmetric=True)

    def K_at(scale):
        u = affine_guess(pts, 0.2, scale)
        b = bc.replace_vals(0.2 * scale * bc.bc_vals)
        _, J_mv = mf(u, tp, b, None)
        return assemble(lambda v: P.T @ J_mv(P @ v), u, tp, b, None)

    K1, K2 = K_at(0.3), K_at(0.9)
    h1, h2 = amg.rebuild(K1), amg.rebuild(K2)
    assert jax.tree_util.tree_structure(h1) == jax.tree_util.tree_structure(h2)

    traces = []

    @jax.jit
    def cycle(pre, r):
        traces.append(1)
        return pre.nodal()(r)

    r = jnp.ones(P.shape[1] - len(MACRO))
    x1, x2 = cycle(h1, r), cycle(h2, r)
    assert len(traces) == 1 and not onp.allclose(onp.asarray(x1), onp.asarray(x2))
