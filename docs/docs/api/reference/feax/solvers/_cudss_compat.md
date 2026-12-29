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

#### factorize

```python
def factorize(csr_values,
              csr_offsets,
              csr_columns,
              *,
              device_id: int = 0,
              mtype_id=1,
              mview_id=1,
              devices=None)
```

Analyze + numerically factorize a CSR matrix, returning a solve-ready token.
``devices``: GPU ordinals for cuDSS multi-GPU (MG) mode, or None.

#### refactorize

```python
def refactorize(token, csr_values)
```

Numerically re-factorize ``token``&#x27;s matrix with new values on the same
pattern, keeping its symbolic analysis (reordering) and its memory.

The returned token replaces ``token`` (feax-cudss renames the entry; using
the old token afterwards re-factorizes it from scratch).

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

