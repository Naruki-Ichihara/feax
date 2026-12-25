"""CHOLMOD falls back to LU on a symmetric indefinite matrix instead of failing.

A Newton tangent past a limit point (or under softening) is symmetric but not
positive definite; the "auto" choice, or the diagonal-positivity heuristic,
can still route it to CHOLMOD.
"""

import importlib.util

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp

jax.config.update("jax_enable_x64", True)

pytestmark = [
    pytest.mark.skipif(jax.default_backend() != "cpu", reason="CHOLMOD is CPU-only"),
    pytest.mark.skipif(importlib.util.find_spec("sksparse") is None,
                       reason="sksparse is not installed"),
]


def _indefinite():
    # symmetric, positive diagonal (passes the SPD heuristic), indefinite
    A = np.array([[1.0, 2.0, 0.0, 0.0],
                  [2.0, 1.0, 0.5, 0.0],
                  [0.0, 0.5, 3.0, 1.0],
                  [0.0, 0.0, 1.0, 2.0]])
    assert np.linalg.eigvalsh(A).min() < 0 and np.all(np.diag(A) > 0)
    return A


@pytest.mark.parametrize("storage", ["full", "upper"])
def test_cholmod_solves_indefinite_by_lu(storage):
    from feax.solvers.direct.cholmod import cholmod_solve
    A = _indefinite()
    S = sp.csr_matrix(A if storage == "full" else np.triu(A))
    b = np.array([1.0, -2.0, 0.5, 3.0])
    x = cholmod_solve(jnp.asarray(b), jnp.asarray(S.data), jnp.asarray(S.indptr, dtype=jnp.int32),
                      jnp.asarray(S.indices, dtype=jnp.int32), lower=False,
                      cache_namespace=f"indefinite-{storage}")
    np.testing.assert_allclose(np.asarray(x), np.linalg.solve(A, b), rtol=1e-12)


def test_cholmod_recovers_for_spd_after_indefinite():
    """The failed factorization is dropped: an SPD matrix with the same pattern
    then goes through Cholesky again and is solved correctly."""
    from feax.solvers.direct.cholmod import cholmod_solve
    A_bad = _indefinite()
    A_good = A_bad.copy(); A_good[0, 1] = A_good[1, 0] = 0.2
    assert np.linalg.eigvalsh(A_good).min() > 0
    b = np.array([1.0, 2.0, 3.0, 4.0])
    for A in (A_bad, A_good, A_bad):
        S = sp.csr_matrix(A)
        x = cholmod_solve(jnp.asarray(b), jnp.asarray(S.data), jnp.asarray(S.indptr, dtype=jnp.int32),
                          jnp.asarray(S.indices, dtype=jnp.int32), lower=False,
                          cache_namespace="indefinite-switch")
        np.testing.assert_allclose(np.asarray(x), np.linalg.solve(A, b), rtol=1e-12)
