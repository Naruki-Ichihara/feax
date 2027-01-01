---
sidebar_label: _cudss_compat
title: feax.solvers._cudss_compat
---

The one place feax calls cuDSS: a thin layer over ``feax_cudss``.

``feax_cudss`` (the ``feax-cudss`` wheel, installed by ``feax[cuda13]``) exposes
cuDSS as JAX FFI calls in phases: ``analyze`` (symbolic analysis and pivot
order), ``factorize`` / ``refactorize`` (numeric factorization) and ``solve``.
feax&#x27;s solvers use the one-shot ``factorize`` / ``solve_with`` / ``CuDSSSolver``
below, so the cuDSS API surface feax depends on lives in exactly one place.
``feax-cudss`` is derived from spineax (MIT).

Notes on the mapping
--------------------
* ``factorize(values, offsets, columns, device_id=, mtype_id=, mview_id=)`` -&gt;
  ``analyze(...)`` then the numeric ``factorize(token, values)``. ``analyze``
  takes the raw cuDSS enum ints feax passes (mtype: general=0/symmetric=1/spd=3;
  mview: full=0/upper=1/lower=2). feax analyzes on every call (a future
  optimisation could reuse the analysed token through ``refactorize``).
* ``solve_with(token, b, device_id=)`` -&gt; ``solve(token, b)``. The device is
  baked into the token at ``analyze`` time, so ``device_id`` is accepted for
  signature compatibility and ignored here.
* ``CuDSSSolver`` is an ``equinox`` module with static pattern fields and a
  ``__call__(b, csr_values) -&gt; (x, aux)`` returning a 2-tuple.
* ``precision=&quot;float32&quot;`` (``CUDSSOptions(factor_precision=&quot;float32&quot;)``):
  cuDSS factorizes an fp32 copy of the fp64 matrix, and ``solve_with`` refines
  the solution in fp64 (``x += M(b - A x)``, ``M`` the fp32 solve) until the
  relative residual is below ``refine_tol``. The token is then a
  :class:``0; ``refactorize`` / ``release`` / ``solve_with`` accept
  it like a plain token.

## MixedToken Objects

```python
class MixedToken(eqx.Module)
```

An fp32 cuDSS factorization of an fp64 matrix, solved with fp64 refinement.

``inner`` is the fp32 factor token; ``values`` / ``offsets`` / ``columns``
are the fp64 matrix, used for the residuals of the refinement (and, in
``jax.grad``, for the derivative of the solve with respect to them), as
cuDSS reads them: with ``mview_id`` 1 or 2 (upper / lower) of a symmetric
``mtype_id`` only one triangle is stored.

#### factorize

```python
def factorize(csr_values,
              csr_offsets,
              csr_columns,
              *,
              device_id: int = 0,
              mtype_id=1,
              mview_id=1,
              devices=None,
              precision: str = "float64",
              refine_tol: float = 1e-10,
              refine_maxiter: int = 30)
```

Analyze + numerically factorize a CSR matrix, returning a solve-ready token.
``devices``: GPU ordinals for cuDSS multi-GPU (MG) mode, or None.

``precision=&quot;float32&quot;`` factorizes an fp32 copy of fp64 values and returns a
:class:`MixedToken`, whose ``solve_with`` refines in fp64 to ``refine_tol``
(relative residual) within ``refine_maxiter`` corrections.

#### refactorize

```python
def refactorize(token, csr_values)
```

Numerically re-factorize ``token``&#x27;s matrix with new values on the same
pattern, keeping its symbolic analysis (reordering) and its memory.

The returned token replaces ``token`` (feax-cudss renames the entry; using
the old token afterwards re-factorizes it from scratch).

#### release

```python
def release(token) -> bool
```

Free the cuDSS entry of ``token`` (plain or :class:`MixedToken`).

#### solve\_with

```python
def solve_with(token, b_values, device_id: int = 0)
```

Solve ``A x = b`` reusing the factorization referenced by ``token``.

``device_id`` is accepted for backward-compatible call sites but ignored:
the device is bound to the token at ``analyze`` time.

## CuDSSSolver Objects

```python
class CuDSSSolver(eqx.Module)
```

cuDSS direct solver wrapper (sparsity pattern static for vmap).

Backed by ``feax_cudss.cudss.solver.analyze`` / ``solve``. ``__call__``
returns ``(x, aux)``; ``aux`` is the factorization token.

