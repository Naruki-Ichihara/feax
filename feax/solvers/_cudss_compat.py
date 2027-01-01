"""The one place feax calls cuDSS: a thin layer over ``feax_cudss``.

``feax_cudss`` (the ``feax-cudss`` wheel, installed by ``feax[cuda13]``) exposes
cuDSS as JAX FFI calls in phases: ``analyze`` (symbolic analysis and pivot
order), ``factorize`` / ``refactorize`` (numeric factorization) and ``solve``.
feax's solvers use the one-shot ``factorize`` / ``solve_with`` / ``CuDSSSolver``
below, so the cuDSS API surface feax depends on lives in exactly one place.
``feax-cudss`` is derived from spineax (MIT).

Notes on the mapping
--------------------
* ``factorize(values, offsets, columns, device_id=, mtype_id=, mview_id=)`` ->
  ``analyze(...)`` then the numeric ``factorize(token, values)``. ``analyze``
  takes the raw cuDSS enum ints feax passes (mtype: general=0/symmetric=1/spd=3;
  mview: full=0/upper=1/lower=2). feax analyzes on every call (a future
  optimisation could reuse the analysed token through ``refactorize``).
* ``solve_with(token, b, device_id=)`` -> ``solve(token, b)``. The device is
  baked into the token at ``analyze`` time, so ``device_id`` is accepted for
  signature compatibility and ignored here.
* ``CuDSSSolver`` is an ``equinox`` module with static pattern fields and a
  ``__call__(b, csr_values) -> (x, aux)`` returning a 2-tuple.
* ``precision="float32"`` (``CUDSSOptions(factor_precision="float32")``):
  cuDSS factorizes an fp32 copy of the fp64 matrix, and ``solve_with`` refines
  the solution in fp64 (``x += M(b - A x)``, ``M`` the fp32 solve) until the
  relative residual is below ``refine_tol``. The token is then a
  :class:`MixedToken`; ``refactorize`` / ``release`` / ``solve_with`` accept
  it like a plain token.
"""

import equinox as eqx
import dataclasses
import logging

import jax
import jax.numpy as jnp
from jax import Array

# Imported eagerly so that importing this module fails with ImportError when
# feax-cudss is absent, which every caller's try/except (and cmg's ``is None``
# sentinel) relies on.
#
# ``analyze`` does the symbolic analysis + pivot order only (an un-factorized
# token) and ``factorize(token, values)`` the numeric factorization; feax's
# one-shot ``factorize`` below chains the two.
from feax_cudss.cudss.solver import (
    analyze as _analyze,
    factorize as _numeric_factorize,
    refactorize as _numeric_refactorize,
    release as _release,
    solve as _solve,
)
BACKEND = "feax-cudss"
PRECISIONS = ("float64", "float32")
logger = logging.getLogger(__name__)


class MixedToken(eqx.Module):
    """An fp32 cuDSS factorization of an fp64 matrix, solved with fp64 refinement.

    ``inner`` is the fp32 factor token; ``values`` / ``offsets`` / ``columns``
    are the fp64 matrix, used for the residuals of the refinement (and, in
    ``jax.grad``, for the derivative of the solve with respect to them), as
    cuDSS reads them: with ``mview_id`` 1 or 2 (upper / lower) of a symmetric
    ``mtype_id`` only one triangle is stored.
    """

    inner: object
    values: Array
    offsets: Array
    columns: Array
    tol: float = eqx.field(static=True)
    maxiter: int = eqx.field(static=True)
    mtype_id: int = eqx.field(static=True, default=1)
    mview_id: int = eqx.field(static=True, default=0)


def _analyze_on(csr_values, csr_offsets, csr_columns, *, device_id, mtype_id, mview_id, devices):
    """``analyze``, in cuDSS multi-GPU (MG) mode when ``devices`` is given."""
    if devices is None:
        return _analyze(csr_values, csr_offsets, csr_columns,
                        mtype_id=mtype_id, mview_id=mview_id, device_id=device_id)
    try:
        return _analyze(csr_values, csr_offsets, csr_columns, mtype_id=mtype_id,
                        mview_id=mview_id, device_id=device_id, devices=tuple(devices))
    except TypeError as e:
        if "devices" not in str(e):
            raise
        raise RuntimeError(
            "CUDSSOptions(devices=...) needs cuDSS multi-GPU (MG) mode, which the "
            "installed feax-cudss does not have: pip install -U feax-cudss") from e


def factorize(csr_values, csr_offsets, csr_columns, *,
              device_id: int = 0, mtype_id=1, mview_id=1, devices=None,
              precision: str = "float64", refine_tol: float = 1e-10,
              refine_maxiter: int = 30):
    """Analyze + numerically factorize a CSR matrix, returning a solve-ready token.
    ``devices``: GPU ordinals for cuDSS multi-GPU (MG) mode, or None.

    ``precision="float32"`` factorizes an fp32 copy of fp64 values and returns a
    :class:`MixedToken`, whose ``solve_with`` refines in fp64 to ``refine_tol``
    (relative residual) within ``refine_maxiter`` corrections.
    """
    if precision not in PRECISIONS:
        raise ValueError(f"cuDSS precision must be one of {PRECISIONS}, got {precision!r}")
    mixed = precision == "float32" and jnp.dtype(csr_values.dtype) == jnp.float64
    values = csr_values.astype(jnp.float32) if mixed else csr_values
    token = _analyze_on(values, csr_offsets, csr_columns, device_id=device_id,
                        mtype_id=mtype_id, mview_id=mview_id, devices=devices)
    token = _numeric_factorize(token, values)
    if not mixed:
        return token
    return MixedToken(token, csr_values, jnp.asarray(csr_offsets, jnp.int32),
                      jnp.asarray(csr_columns, jnp.int32), float(refine_tol),
                      int(refine_maxiter), int(mtype_id), int(mview_id))


def refactorize(token, csr_values):
    """Numerically re-factorize ``token``'s matrix with new values on the same
    pattern, keeping its symbolic analysis (reordering) and its memory.

    The returned token replaces ``token`` (feax-cudss renames the entry; using
    the old token afterwards re-factorizes it from scratch).
    """
    if isinstance(token, MixedToken):
        inner = _numeric_refactorize(token.inner, csr_values.astype(jnp.float32))
        return dataclasses.replace(token, inner=inner, values=csr_values)
    return _numeric_refactorize(token, csr_values)


def release(token) -> bool:
    """Free the cuDSS entry of ``token`` (plain or :class:`MixedToken`)."""
    return _release(token.inner if isinstance(token, MixedToken) else token)


def _warn_not_converged(res, tol):
    logger.warning(
        "cuDSS float32 factor: fp64 refinement stopped at relative residual %.2e "
        "(refine_tol %.1e). Raise CUDSSOptions.refine_maxiter, or use "
        "factor_precision='float64' for this matrix.", float(res), tol)


def _refine(inner, matvec, b, tol, maxiter):
    """x = M b, then x += M (b - A x) until |b - A x| <= tol |b|; M = fp32 solve."""
    def M(r):
        return _solve(inner, r.astype(jnp.float32)).astype(b.dtype)

    bn = jnp.linalg.norm(b)
    x = M(b)
    r = b - matvec(x)

    def cond(s):
        _, r, k = s
        return (jnp.linalg.norm(r) > tol * bn) & (k < maxiter)

    def body(s):
        x, r, k = s
        x = x + M(r)
        return x, b - matvec(x), k + 1

    x, r, k = jax.lax.while_loop(cond, body, (x, r, jnp.asarray(0)))
    rel = jnp.linalg.norm(r) / jnp.where(bn > 0, bn, 1.0)
    jax.lax.cond(rel > tol, lambda v: jax.debug.callback(_warn_not_converged, v, tol),
                 lambda v: None, rel)
    return x


def _matvecs(values, offsets, columns, mtype_id, mview_id):
    """``(A @ x, A.T @ x)`` of the matrix cuDSS factorizes from this CSR: the
    stored entries, or, for a symmetric type with upper / lower view, the
    symmetric matrix of the stored triangle ``T``: ``T + T.T - diag(T)``."""
    from feax.csr import CSRMatrix
    n = offsets.shape[-1] - 1
    T = CSRMatrix(values, offsets, columns, (n, n))
    if mtype_id == 0 or mview_id == 0:                   # general, or full storage
        return (lambda x: T @ x), T.rmatvec
    rows = T._row_of_slot()
    diag = jax.ops.segment_sum(jnp.where(rows == columns, values, 0.0), rows, num_segments=n)
    mv = lambda x: T @ x + T.rmatvec(x) - diag * x
    return mv, mv


def _mixed_solve(token: MixedToken, b):
    mv, _ = _matvecs(token.values, token.offsets, token.columns, token.mtype_id, token.mview_id)
    mv0, rmv0 = _matvecs(jax.lax.stop_gradient(token.values), token.offsets, token.columns,
                         token.mtype_id, token.mview_id)
    inner = jax.lax.stop_gradient(token.inner)
    inner_t = dataclasses.replace(inner, transposed=not inner.transposed)
    return jax.lax.custom_linear_solve(
        mv, b,
        lambda _mv, rhs: _refine(inner, mv0, rhs, token.tol, token.maxiter),
        lambda _mv, rhs: _refine(inner_t, rmv0, rhs, token.tol, token.maxiter))


def solve_with(token, b_values, device_id: int = 0):
    """Solve ``A x = b`` reusing the factorization referenced by ``token``.

    ``device_id`` is accepted for backward-compatible call sites but ignored:
    the device is bound to the token at ``analyze`` time.
    """
    if isinstance(token, MixedToken):
        return _mixed_solve(token, b_values)
    return _solve(token, b_values)


class CuDSSSolver(eqx.Module):
    """cuDSS direct solver wrapper (sparsity pattern static for vmap).

    Backed by ``feax_cudss.cudss.solver.analyze`` / ``solve``. ``__call__``
    returns ``(x, aux)``; ``aux`` is the factorization token.
    """

    csr_offsets: Array = eqx.field(static=True)
    csr_columns: Array = eqx.field(static=True)
    device_id: int = eqx.field(static=True)
    mtype_id: int = eqx.field(static=True)
    mview_id: int = eqx.field(static=True)
    devices: tuple = eqx.field(static=True, default=None)
    precision: str = eqx.field(static=True, default="float64")
    refine_tol: float = eqx.field(static=True, default=1e-10)
    refine_maxiter: int = eqx.field(static=True, default=30)

    def __call__(self, b, csr_values):
        token = factorize(csr_values, self.csr_offsets, self.csr_columns,
                          mtype_id=self.mtype_id, mview_id=self.mview_id,
                          device_id=self.device_id, devices=self.devices,
                          precision=self.precision, refine_tol=self.refine_tol,
                          refine_maxiter=self.refine_maxiter)
        return solve_with(token, b), token
