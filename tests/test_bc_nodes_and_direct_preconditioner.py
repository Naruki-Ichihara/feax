"""DirichletBCSpec(nodes=...) and create_direct_preconditioner (a direct
factorization usable as a jit-argument preconditioner)."""

import jax
import jax.numpy as jnp
import numpy as onp
import pytest
import scipy.sparse as sp

import feax as fe
from feax.csr import CSRMatrix
from feax.solvers.options import MatrixProperty, resolve_direct_solver
from feax.problem import MatrixView

jax.config.update("jax_enable_x64", True)


class Elastic(fe.Problem):
    def get_energy_density(self):
        def psi(h):
            e = 0.5 * (h + h.T)
            return jnp.sum(e * e) + jnp.trace(e) ** 2
        return psi


@pytest.fixture(scope="module")
def problem():
    from feax.mesh import box_mesh
    mesh = box_mesh(1.0, mesh_size=1 / 3)
    return Elastic(mesh, vec=3, dim=3, ele_type="HEX8")


def test_nodes_match_location(problem):
    pts = onp.asarray(problem.mesh[0].points)
    z0 = onp.isclose(pts[:, 2], pts[:, 2].min())
    by_location = fe.DirichletBC.from_specs(problem, [
        fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[2], pts[:, 2].min()), component="all",
                           value=lambda p: 0.1 * p[0]),
        fe.DirichletBCSpec(location=lambda p: jnp.isclose(p[2], pts[:, 2].max()), component="z",
                           value=-0.2)])
    by_nodes = fe.DirichletBC.from_specs(problem, [
        fe.DirichletBCSpec(nodes=onp.flatnonzero(z0)[::-1], component="all",     # any order
                           value=lambda p: 0.1 * p[0]),
        fe.DirichletBCSpec(nodes=onp.isclose(pts[:, 2], pts[:, 2].max()),         # a mask
                           component="z", value=-0.2)])
    assert onp.array_equal(onp.asarray(by_location.bc_rows), onp.asarray(by_nodes.bc_rows))
    assert onp.allclose(onp.asarray(by_location.bc_vals), onp.asarray(by_nodes.bc_vals))


def test_nodes_validation(problem):
    with pytest.raises(ValueError):
        fe.DirichletBCSpec(component="x")                         # neither
    with pytest.raises(ValueError):
        fe.DirichletBCSpec(location=lambda p: True, nodes=[0], component="x")   # both
    with pytest.raises(ValueError):
        fe.DirichletBCSpec(nodes=[0])                             # no component
    with pytest.raises(ValueError):
        fe.DirichletBC.from_specs(problem, [fe.DirichletBCSpec(nodes=[10 ** 7], component="x")])
    # positional use is unchanged
    spec = fe.DirichletBCSpec(lambda p: True, "x", 1.0)
    assert spec.component == 0 and spec.value(None) == 1.0


def _matrix(seed, n=60):
    """Symmetric indefinite sparse test matrix with the same pattern for every seed."""
    A = sp.random(n, n, density=0.08, random_state=1, format="csr")
    A = (A + A.T + sp.diags(onp.linspace(-3.0, 5.0, n))).tocsr()
    A.sort_indices()
    rng = onp.random.default_rng(seed)
    data = A.data * (1.0 + 0.05 * rng.standard_normal(A.nnz))
    A = sp.csr_matrix((data, A.indices, A.indptr), shape=A.shape)
    A = ((A + A.T) * 0.5).tocsr()
    A.sort_indices()
    return A


def test_direct_preconditioner_inside_jit():
    """GMRES on A, preconditioned by the factorization of A itself: one compiled
    loop, converged at once; a re-factorization (new values) reuses the compiled
    solve."""
    opts = resolve_direct_solver(fe.DirectSolverOptions(), MatrixProperty.SYMMETRIC, MatrixView.FULL)
    factor = fe.create_direct_preconditioner(opts)
    traces = []

    @jax.jit
    def solve(K, M, b):
        traces.append(1)
        x, _ = jax.scipy.sparse.linalg.gmres(lambda v: K @ v, b, M=M, tol=1e-12, atol=0.0,
                                             restart=5, maxiter=1)
        return x

    b = jnp.asarray(onp.random.default_rng(0).standard_normal(60))
    for seed in (0, 1):
        A = _matrix(seed)
        K = CSRMatrix(jnp.asarray(A.data), jnp.asarray(A.indptr, dtype=jnp.int32),
                      jnp.asarray(A.indices, dtype=jnp.int32), A.shape)
        x = solve(K, factor(K), b)
        ref = sp.linalg.spsolve(A.tocsc(), onp.asarray(b))
        assert onp.allclose(onp.asarray(x), ref, atol=1e-9 * abs(ref).max())
    assert len(traces) == 1


@pytest.mark.skipif(not fe.solvers.options.has_cudss(), reason="needs cuDSS")
def test_direct_preconditioner_float32_factor():
    """CUDSSOptions(factor_precision="float32"): M is the fp32 factorization,
    applied once (no refinement); GMRES in fp64 still converges to the solution."""
    from feax.solvers._cudss_compat import MixedToken
    opts = resolve_direct_solver(
        fe.DirectSolverOptions(cudss_options=fe.CUDSSOptions(factor_precision="float32")),
        MatrixProperty.SYMMETRIC, MatrixView.FULL)
    assert opts.cudss_options.factor_precision == "float32"
    factor = fe.create_direct_preconditioner(opts)
    A = _matrix(0)
    K = CSRMatrix(jnp.asarray(A.data), jnp.asarray(A.indptr, dtype=jnp.int32),
                  jnp.asarray(A.indices, dtype=jnp.int32), A.shape)
    M = factor(K)
    assert isinstance(M.args[0], MixedToken)
    b = jnp.asarray(onp.random.default_rng(0).standard_normal(60))
    x, _ = jax.jit(lambda M, b: jax.scipy.sparse.linalg.gmres(
        lambda v: K @ v, b, M=M, tol=1e-12, atol=0.0, restart=10, maxiter=3))(M, b)
    ref = sp.linalg.spsolve(A.tocsc(), onp.asarray(b))
    assert onp.allclose(onp.asarray(x), ref, atol=1e-9 * abs(ref).max())
