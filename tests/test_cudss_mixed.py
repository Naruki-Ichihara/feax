"""CUDSSOptions(factor_precision="float32"): fp32 cuDSS factor, fp64 refinement.

The solution and the gradients must match the fp64 factorization to refinement
accuracy, through every path that takes CUDSSOptions (the plain direct solve, the
reused factorization of forward + adjoint), and through ``jax.grad`` with respect
to the matrix values and the right-hand side at the cuDSS layer.

Requires CUDA and feax-cudss (marked ``cuda``).
"""
import logging

import jax
import jax.numpy as np
import numpy as onp
import pytest

import feax as fe


def _has_cudss():
    try:
        import feax.solvers._cudss_compat  # noqa: F401
        return len(jax.devices("gpu")) > 0
    except Exception:
        return False


pytestmark = [pytest.mark.cuda,
              pytest.mark.skipif(not _has_cudss(), reason="cuDSS / GPU not available")]


def _bc(problem, tol):
    left = lambda p: np.isclose(p[0], 0., tol)
    return fe.DirichletBCConfig([
        fe.DirichletBCSpec(location=left, component="all", value=0.)]).create_bc(problem)


def _opts(precision, **kw):
    return fe.DirectSolverOptions(
        cudss_options=fe.CUDSSOptions(factor_precision=precision), **kw)


def test_options_validation():
    assert fe.CUDSSOptions().factor_precision == "float64"
    assert fe.CUDSSOptions(factor_precision="float32").factor_kwargs == dict(
        precision="float32", refine_tol=1e-10, refine_maxiter=30)
    with pytest.raises(ValueError):
        fe.CUDSSOptions(factor_precision="float16")
    with pytest.raises(ValueError):
        fe.CUDSSOptions(refine_tol=0.0)


def test_auto_resolution_keeps_precision():
    from feax.problem import MatrixView
    from feax.solvers.options import MatrixProperty, resolve_direct_solver
    opts = fe.DirectSolverOptions(cudss_options=fe.CUDSSOptions(
        factor_precision="float32", refine_tol=1e-9, refine_maxiter=7))
    co = resolve_direct_solver(opts, MatrixProperty.SPD, MatrixView.FULL).cudss_options
    assert (co.factor_precision, co.refine_tol, co.refine_maxiter) == ("float32", 1e-9, 7)
    assert co.matrix_type == fe.CUDSSMatrixType.SPD


@pytest.mark.parametrize("reuse", [False, True])
def test_solver_takes_float32_path(reuse, linear_elasticity_problem_upper, traced_params,
                                   material_params, caplog):
    """No refinement allowed and an unreachable tolerance: the fp32 path must warn
    (the fp64 path would not), so create_solver really factorizes in fp32."""
    problem = linear_elasticity_problem_upper
    bc = _bc(problem, material_params["tol"])
    u0 = fe.zero_like_initial_guess(problem, bc)
    co = fe.CUDSSOptions(factor_precision="float32", refine_tol=1e-30, refine_maxiter=0)
    solver = fe.create_solver(problem, bc, linear=True, traced_params=traced_params,
                              solver_options=fe.DirectSolverOptions(
                                  cudss_options=co, reuse_factorization=reuse))
    with caplog.at_level(logging.WARNING, logger="feax.solvers._cudss_compat"):
        solver(traced_params, u0).block_until_ready()
        jax.effects_barrier()
    assert any("refinement stopped" in r.message for r in caplog.records)


@pytest.mark.parametrize("problem_name", ["linear_elasticity_problem",
                                          "linear_elasticity_problem_upper"])
def test_float32_factor_matches_float64(problem_name, request, traced_params, material_params):
    problem = request.getfixturevalue(problem_name)
    bc = _bc(problem, material_params["tol"])
    u0 = fe.zero_like_initial_guess(problem, bc)
    sols = {}
    for prec in ("float64", "float32"):
        solver = fe.create_solver(problem, bc, solver_options=_opts(prec), linear=True,
                                  traced_params=traced_params)
        sols[prec] = solver(traced_params, u0)
    ref = float(np.max(np.abs(sols["float64"])))
    assert ref > 0
    assert float(np.max(np.abs(sols["float32"] - sols["float64"]))) < 1e-8 * ref


@pytest.mark.parametrize("reuse", [False, True])
def test_float32_factor_gradient(reuse, linear_elasticity_problem_upper, traced_params,
                                 material_params):
    problem = linear_elasticity_problem_upper
    bc = _bc(problem, material_params["tol"])
    u0 = fe.zero_like_initial_guess(problem, bc)
    grads = {}
    for prec in ("float64", "float32"):
        solver = fe.create_solver(problem, bc, solver_options=_opts(prec, reuse_factorization=reuse),
                                  linear=True, traced_params=traced_params)
        loss = lambda tp: np.sum(solver(tp, u0) ** 2)
        grads[prec] = jax.grad(loss)(traced_params).surface_vars[0][0]
    scale = float(np.max(np.abs(grads["float64"]))) + 1e-30
    assert float(np.max(np.abs(grads["float32"] - grads["float64"]))) / scale < 1e-7


def _small_csr(symmetric, n=60, seed=0):
    """A random, well-conditioned sparse matrix (diagonally dominant) as CSR."""
    rng = onp.random.default_rng(seed)
    A = onp.zeros((n, n))
    for i in range(n):
        for j in rng.choice(n, 5, replace=False):
            A[i, j] += rng.normal()
    if symmetric:
        A = A + A.T
    A += onp.diag(onp.abs(A).sum(1) + 1.0)
    rows, cols = onp.nonzero(A)
    indptr = onp.concatenate([[0], onp.cumsum(onp.bincount(rows, minlength=n))])
    return (np.asarray(A[rows, cols]), np.asarray(indptr, np.int32),
            np.asarray(cols, np.int32), np.asarray(A))


@pytest.mark.parametrize("mtype_id", [0, 3])          # GENERAL (LU), SPD (Cholesky)
def test_compat_layer_solve_and_grad(mtype_id):
    from feax.solvers._cudss_compat import MixedToken, factorize, refactorize, release, solve_with
    vals, ip, ix, A = _small_csr(symmetric=mtype_id != 0)
    b = np.asarray(onp.random.default_rng(1).normal(size=A.shape[0]))

    def x_of(v, rhs, prec):
        tok = factorize(v, ip, ix, mtype_id=mtype_id, mview_id=0, precision=prec,
                        refine_tol=1e-13)
        return solve_with(tok, rhs)

    tok = factorize(vals, ip, ix, mtype_id=mtype_id, mview_id=0, precision="float32")
    assert isinstance(tok, MixedToken)
    x = solve_with(tok, b)
    assert float(np.linalg.norm(A @ x - b) / np.linalg.norm(b)) < 1e-10
    tok = refactorize(tok, 2.0 * vals)                  # same pattern, new values
    x2 = solve_with(tok, b)
    assert float(np.max(np.abs(x2 - 0.5 * x))) < 1e-9 * float(np.max(np.abs(x)))
    release(tok)

    # derivatives w.r.t. the values (through the fp64 matvec) and the rhs
    # (through the transposed fp32 solve, refined in fp64)
    w = np.asarray(onp.random.default_rng(2).normal(size=A.shape[0]))
    loss = lambda v, rhs, prec: np.dot(w, x_of(v, rhs, prec))
    g64 = jax.grad(loss, argnums=(0, 1))(vals, b, "float64")
    g32 = jax.grad(loss, argnums=(0, 1))(vals, b, "float32")
    for a, c in zip(g32, g64):
        assert float(np.max(np.abs(a - c))) < 1e-9 * float(np.max(np.abs(c)))


@pytest.mark.parametrize("mview_id", [1, 2])          # upper, lower triangle stored
def test_compat_layer_triangular_view(mview_id):
    from feax.solvers._cudss_compat import factorize, solve_with
    _, _, _, A = _small_csr(symmetric=True)
    T = onp.triu(onp.asarray(A)) if mview_id == 1 else onp.tril(onp.asarray(A))
    rows, cols = onp.nonzero(T)
    ip = np.asarray(onp.concatenate([[0], onp.cumsum(onp.bincount(rows, minlength=len(T)))]),
                    np.int32)
    vals, ix = np.asarray(T[rows, cols]), np.asarray(cols, np.int32)
    b = np.asarray(onp.random.default_rng(3).normal(size=len(T)))
    x_of = lambda v, prec: solve_with(factorize(v, ip, ix, mtype_id=3, mview_id=mview_id,
                                                precision=prec, refine_tol=1e-13), b)
    x = x_of(vals, "float32")
    assert float(np.linalg.norm(A @ x - b) / np.linalg.norm(b)) < 1e-11
    w = np.asarray(onp.random.default_rng(4).normal(size=len(T)))
    g32 = jax.grad(lambda v: np.dot(w, x_of(v, "float32")))(vals)
    g64 = jax.grad(lambda v: np.dot(w, x_of(v, "float64")))(vals)
    assert float(np.max(np.abs(g32 - g64))) < 1e-9 * float(np.max(np.abs(g64)))


def test_not_converged_warns(caplog):
    from feax.solvers._cudss_compat import factorize, solve_with
    vals, ip, ix, A = _small_csr(symmetric=True)
    b = np.ones(A.shape[0])
    tok = factorize(vals, ip, ix, mtype_id=3, mview_id=0, precision="float32",
                    refine_tol=1e-30, refine_maxiter=0)
    with caplog.at_level(logging.WARNING, logger="feax.solvers._cudss_compat"):
        solve_with(tok, b).block_until_ready()
        jax.effects_barrier()
    assert any("refinement stopped" in r.message for r in caplog.records)
