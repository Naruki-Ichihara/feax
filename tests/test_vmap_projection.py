"""feax.vmap of reduced (projection=) solvers: a cantilever whose end face is
tied to a rigid body (6 dofs), batched over stiffness and load, against
per-case reduced solves."""
import jax
import jax.numpy as jnp
import numpy as onp
import pytest
from jax.experimental import sparse as jsparse

import feax as fe

jax.config.update("jax_enable_x64", True)

LX, LY, LZ = 2.0, 0.5, 0.5


class Elasticity(fe.Problem):
    def get_tensor_map(self):
        def stress(u_grad, E):
            nu = 0.3
            mu = E / (2 * (1 + nu))
            lam = E * nu / ((1 + nu) * (1 - 2 * nu))
            eps = 0.5 * (u_grad + u_grad.T)
            return lam * jnp.trace(eps) * jnp.eye(3) + 2 * mu * eps
        return stress

    def get_surface_maps(self):
        return [lambda u, x, tx, ty, tz: jnp.array([tx, ty, tz])]


def rigid_tie(points, face_nodes, centre):
    """P (n_full, n_red): every dof of the free nodes kept, the face nodes'
    dofs replaced by the 6 rigid-body dofs (translation, small rotation about
    ``centre``) appended at the end."""
    n_nodes = points.shape[0]
    on_face = onp.zeros(n_nodes, bool)
    on_face[face_nodes] = True
    free_dofs = onp.flatnonzero(onp.repeat(~on_face, 3))
    n_red = free_dofs.size + 6
    rows, cols, vals = list(free_dofs), list(range(free_dofs.size)), [1.0] * free_dofs.size
    t0 = free_dofs.size
    for n in face_nodes:
        r = points[n] - centre
        # u = t + theta x r
        lin = {0: [(t0 + 0, 1.0), (t0 + 4, r[2]), (t0 + 5, -r[1])],
               1: [(t0 + 1, 1.0), (t0 + 5, r[0]), (t0 + 3, -r[2])],
               2: [(t0 + 2, 1.0), (t0 + 3, r[1]), (t0 + 4, -r[0])]}
        for c, terms in lin.items():
            for col, v in terms:
                if v != 0.0:
                    rows.append(3 * n + c)
                    cols.append(col)
                    vals.append(v)
    idx = onp.stack([rows, cols], axis=1)
    return jsparse.BCOO((jnp.asarray(vals), jnp.asarray(idx)), shape=(3 * n_nodes, n_red))


@pytest.fixture(scope="module")
def s():
    mesh = fe.mesh.box_mesh((LX, LY, LZ), mesh_size=0.25, element_type="HEX8")
    pts = onp.asarray(mesh.points)
    right = lambda p: jnp.isclose(p[0], LX, atol=1e-6)
    problem = Elasticity(mesh, vec=3, dim=3, ele_type="HEX8", location_fns=[right])
    bc = fe.DirichletBCConfig([fe.DirichletBCSpec(
        lambda p: jnp.isclose(p[0], 0.0, atol=1e-6), "all", 0.0)]).create_bc(problem)
    ts = fe.TracedStructure.from_problem(problem, free_scratch=False)
    u0 = fe.zero_like_initial_guess(problem, bc)
    face = onp.flatnonzero(onp.isclose(pts[:, 0], LX))
    P = rigid_tie(pts, face, onp.array([LX, LY / 2, LZ / 2]))

    N = 4
    n_nodes = pts.shape[0]
    E = jnp.exp(0.3 * jax.random.normal(jax.random.PRNGKey(1), (N, n_nodes)))
    unit = fe.TracedParams.create_uniform_surface_var(problem, 1.0)
    f = jnp.array([[0.0, 0.0, -1e-3], [1e-3, 0.0, 0.0], [0.0, 1e-3, 5e-4], [-5e-4, 2e-4, -1e-3]])
    loads = tuple(jnp.stack([unit * f[k, c] for k in range(N)]) for c in range(3))
    tp0 = fe.TracedParams(volume_vars=(E[0],), surface_vars=[tuple(l[0] for l in loads)])
    tps = [fe.TracedParams(volume_vars=(E[i],), surface_vars=[tuple(l[i] for l in loads)])
           for i in range(N)]
    tp_batch = fe.TracedParams(volume_vars=(E,), surface_vars=[loads])

    cg = fe.KrylovSolverOptions(solver="cg", tol=1e-12, atol=1e-14, maxiter=5000)
    single = fe.create_solver(problem, bc, cg, projection=P, traced_params=tp0)
    ref = jnp.stack([single(tp, u0).dofs for tp in tps])
    w = jax.random.normal(jax.random.PRNGKey(2), u0.shape)
    loss = lambda tp: jnp.sum(w * single(tp, u0).dofs)
    g_ref = jnp.stack([jax.grad(loss)(tp).volume_vars[0] for tp in tps])
    return dict(problem=problem, bc=bc, ts=ts, u0=u0, P=P, face=face, single=single, ref=ref,
                w=w, g_ref=g_ref, tp_batch=tp_batch, N=N, cg=cg)


def _rel(a, b):
    return float(jnp.abs(a - b).max() / jnp.abs(b).max())


def test_reduced_structure_matches_dense(s):
    """reduce_values / restrict / prolong against dense PᵀJP, Pᵀr, Px."""
    b = fe.vmap(s["single"], in_axes=fe.TracedParams(volume_vars=(0,), surface_vars=[(0, 0, 0)]))
    rs = b.structure(s["ts"])
    tp = fe.TracedParams(volume_vars=(s["tp_batch"].volume_vars[0][0],),
                         surface_vars=[tuple(l[0] for l in s["tp_batch"].surface_vars[0])])
    J = s["single"].assemble(s["u0"], tp, traced_structure=s["ts"])
    Pd = onp.asarray(s["P"].todense())
    n = J.indptr.shape[0] - 1
    Jd = onp.zeros((n, n))
    ip, ix, jv = onp.asarray(J.indptr), onp.asarray(J.indices), onp.asarray(J.data)
    for r in range(n):
        Jd[r, ix[ip[r]:ip[r + 1]]] += jv[ip[r]:ip[r + 1]]
    R = Pd.T @ Jd @ Pd
    vals = onp.asarray(rs.reduce_values(J.data))
    rip, rix = onp.asarray(rs.csr_indptr), onp.asarray(rs.csr_indices)
    Rd = onp.zeros_like(R)
    for r in range(R.shape[0]):
        Rd[r, rix[rip[r]:rip[r + 1]]] += vals[rip[r]:rip[r + 1]]
    assert onp.abs(Rd - R).max() <= 1e-12 * onp.abs(R).max()
    v = onp.asarray(jax.random.normal(jax.random.PRNGKey(3), (n,)))
    x = onp.asarray(jax.random.normal(jax.random.PRNGKey(4), (Pd.shape[1],)))
    assert onp.allclose(onp.asarray(rs.restrict(jnp.asarray(v))), Pd.T @ v)
    assert onp.allclose(onp.asarray(rs.prolong(jnp.asarray(x))), Pd @ x)


@pytest.mark.parametrize("pc,share,chunk", [("shared_factor", None, None),
                                            ("shared_factor", 2, 1),
                                            ("jacobi", None, 2)])
def test_reduced_batch_matches_per_case(s, pc, share, chunk):
    if pc == "shared_factor" and not fe.solvers.options.has_cudss():
        pytest.skip("needs cuDSS")
    precond = fe.shared_factor() if pc == "shared_factor" else fe.jacobi()
    b = fe.vmap(s["single"], in_axes=0, options=s["cg"], preconditioner=precond,
                share=share, chunk=chunk, return_info=True)
    assert b.kind == "lhs"
    U, info = b(s["tp_batch"], s["u0"], s["ts"])
    assert bool(onp.all(onp.asarray(info.converged)))
    assert _rel(U.dofs, s["ref"]) < 1e-8
    # the tied face moves rigidly: u = t + theta x r on every face node
    u = onp.asarray(U.dofs[0]).reshape(-1, 3)[s["face"]]
    assert onp.linalg.matrix_rank(u - u.mean(axis=0), tol=1e-9 * onp.abs(u).max()) <= 2


def test_reduced_batch_gradient_and_jit(s):
    precond = fe.shared_factor() if fe.solvers.options.has_cudss() else fe.jacobi()
    b = fe.vmap(s["single"], in_axes=0, options=s["cg"], preconditioner=precond)
    rs = b.structure(s["ts"])

    @jax.jit
    def loss(tp, rs):
        U = b(tp, s["u0"], traced_structure=rs).dofs
        return jnp.sum(U * s["w"][None, :])
    g = jax.grad(loss)(s["tp_batch"], rs).volume_vars[0]
    assert _rel(g, s["g_ref"]) < 1e-6


def test_reduced_batch_rejects_rhs_and_direct(s):
    with pytest.raises(NotImplementedError):
        fe.vmap(s["single"], in_axes=0, batch="rhs")
    with pytest.raises(NotImplementedError):
        fe.vmap(s["single"], in_axes=0, options=fe.DirectSolverOptions(solver="spsolve"))


def test_reduced_load_on_reference_node(s):
    """A load on the rigid body's dofs (reduced_load) equals the same
    resultant spread as a uniform traction over the tied face."""
    precond = fe.shared_factor() if fe.solvers.options.has_cudss() else fe.jacobi()
    b = fe.vmap(s["single"], in_axes=0, options=s["cg"], preconditioner=precond)
    rs = b.structure(s["ts"])
    E = s["tp_batch"].volume_vars[0]
    loads = s["tp_batch"].surface_vars[0]
    zero = tuple(jnp.zeros_like(l) for l in loads)
    tp_free = fe.TracedParams(volume_vars=(E,), surface_vars=[zero])
    # feax applies -t for a surface map value t; the face is LY x LZ
    resultant = -jnp.stack([l[:, 0, 0] for l in loads], axis=1) * (LY * LZ)
    F_red = jnp.zeros((s["N"], b.n_reduced)).at[:, -6:-3].set(resultant)
    U = b(tp_free, s["u0"], traced_structure=rs, reduced_load=F_red).dofs
    assert _rel(U, s["ref"]) < 1e-8

    # gradient w.r.t. the reduced load: finite difference of one component
    loss = lambda F: jnp.sum(b(tp_free, s["u0"], traced_structure=rs, reduced_load=F).dofs
                             * s["w"][None, :])
    g = jax.grad(loss)(F_red)
    h = 1e-3 * float(jnp.abs(F_red).max())
    dF = jnp.zeros_like(F_red).at[1, -4].set(h)
    fd = (loss(F_red + dF) - loss(F_red - dF)) / (2 * h)
    assert abs(float(g[1, -4]) - float(fd)) <= 1e-6 * abs(float(fd))

    with pytest.raises(ValueError):
        b(tp_free, s["u0"], traced_structure=rs, reduced_load=F_red[:, :-1])


def test_reduced_load_only_batch(s):
    """in_axes=None: one operator for all cases, the cases set by reduced_load."""
    precond = fe.shared_factor() if fe.solvers.options.has_cudss() else fe.jacobi()
    E0 = s["tp_batch"].volume_vars[0][0]
    loads = s["tp_batch"].surface_vars[0]
    zero = tuple(jnp.zeros_like(l[0]) for l in loads)
    tp_free = fe.TracedParams(volume_vars=(E0,), surface_vars=[zero])
    b = fe.vmap(s["single"], in_axes=None, options=s["cg"], preconditioner=precond,
                share=s["N"], chunk=2, return_info=True)
    rs = b.structure(s["ts"])
    resultant = -jnp.stack([l[:, 0, 0] for l in loads], axis=1) * (LY * LZ)
    F_red = jnp.zeros((s["N"], b.n_reduced)).at[:, -6:-3].set(resultant)
    U, info = b(tp_free, s["u0"], traced_structure=rs, reduced_load=F_red)
    ref = jnp.stack([s["single"](fe.TracedParams(volume_vars=(E0,),
                                                 surface_vars=[tuple(l[i] for l in loads)]),
                                 s["u0"]).dofs for i in range(s["N"])])
    assert _rel(U.dofs, ref) < 1e-8
    if fe.solvers.options.has_cudss():
        assert int(onp.asarray(info.iterations).max()) <= 2      # exact shared factor

    # gradient w.r.t. the shared stiffness: sum of the per-case gradients
    loss = lambda E: jnp.sum(b(fe.TracedParams(volume_vars=(E,), surface_vars=[zero]),
                               s["u0"], traced_structure=rs, reduced_load=F_red)[0].dofs
                             * s["w"][None, :])
    g = jax.grad(loss)(E0)
    single_loss = lambda E, i: jnp.sum(s["w"] * s["single"](fe.TracedParams(
        volume_vars=(E,), surface_vars=[tuple(l[i] for l in loads)]), s["u0"]).dofs)
    g_ref = sum(jax.grad(single_loss)(E0, i) for i in range(s["N"]))
    assert _rel(g, g_ref) < 1e-6
    with pytest.raises(ValueError):
        b(tp_free, s["u0"], traced_structure=rs)
