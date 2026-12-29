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
"""

import equinox as eqx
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
    release,
    solve as _solve,
)
BACKEND = "feax-cudss"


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
              device_id: int = 0, mtype_id=1, mview_id=1, devices=None):
    """Analyze + numerically factorize a CSR matrix, returning a solve-ready token.
    ``devices``: GPU ordinals for cuDSS multi-GPU (MG) mode, or None."""
    token = _analyze_on(csr_values, csr_offsets, csr_columns, device_id=device_id,
                        mtype_id=mtype_id, mview_id=mview_id, devices=devices)
    return _numeric_factorize(token, csr_values)


def refactorize(token, csr_values):
    """Numerically re-factorize ``token``'s matrix with new values on the same
    pattern, keeping its symbolic analysis (reordering) and its memory.

    The returned token replaces ``token`` (feax-cudss renames the entry; using
    the old token afterwards re-factorizes it from scratch).
    """
    return _numeric_refactorize(token, csr_values)


def solve_with(token, b_values, device_id: int = 0):
    """Solve ``A x = b`` reusing the factorization referenced by ``token``.

    ``device_id`` is accepted for backward-compatible call sites but ignored:
    the device is bound to the token at ``analyze`` time.
    """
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

    def __call__(self, b, csr_values):
        token = _analyze_on(csr_values, self.csr_offsets, self.csr_columns,
                            mtype_id=self.mtype_id, mview_id=self.mview_id,
                            device_id=self.device_id, devices=self.devices)
        token = _numeric_factorize(token, csr_values)
        return _solve(token, b), token
