---
sidebar_label: asd
title: feax.asd
---

Automatic Sparse Differentiation (ASD) utilities, built on `asdex`.

feax&#x27;s standard volume assembly does NOT go through this module: the
element-dense ``jacfwd`` + slot-map scatter is already optimal when the
sparsity is the mesh connectivity (a global coloring would need ``max row nnz``
colors — more kernel evaluations than the element dimension). This module
covers the places where a sparse operator is needed but its pattern is *not*
the plain connectivity:

* **extra residual terms** — arbitrary user coupling with unknown sparsity:
  :func:`detect_jacobian_pattern` / :func:`sparse_jacobian_fn` (used by the
  assembled ``extra_residual_fn`` solver path, enabling direct solvers).
* **reduced periodic operators** ``PᵀJP`` — pattern by boolean triple product
  (:func:``1), values by colored probes of the
  matrix-free action (:func:``2); enables direct/AMG solves
  for periodic problems.
* **design-space Hessians** ``d²J/dρ²`` — :func:``5 with
  symmetric (star) coloring + HVPs, for second-order design optimization.
* **verification** — :func:``6 checks feax&#x27;s hand-built
  CSR pattern against detection on the actual residual.

All factories return functions with a FIXED sparsity structure (jit-safe) that
produce :class:``7 — the operator type the feax solver stack
consumes.

#### detect\_jacobian\_pattern

```python
def detect_jacobian_pattern(f: Callable, x_sample) -> sp.csr_matrix
```

Global Jacobian sparsity of ``f`` (valid for all inputs) as boolean CSR.

Uses asdex&#x27;s jaxpr abstract interpretation — no derivative evaluation.

#### detect\_hessian\_pattern

```python
def detect_hessian_pattern(f: Callable, x_sample) -> sp.csr_matrix
```

Global Hessian sparsity of scalar ``f`` as boolean CSR.

#### connectivity\_pattern

```python
def connectivity_pattern(problem) -> sp.csr_matrix
```

feax&#x27;s assembled CSR pattern (mesh connectivity) as boolean CSR.

Requires ``MatrixView.FULL`` (UPPER/LOWER store a triangular view whose
pattern is not the full operator&#x27;s).

#### reduced\_operator\_pattern

```python
def reduced_operator_pattern(P, K_pattern) -> sp.csr_matrix
```

Sparsity of the Galerkin product ``PᵀKP`` by boolean triple product.

``P`` is the (n_full, n_reduced) prolongation (BCOO/scipy/dense);
``K_pattern`` any pattern accepted by this module (e.g.
:func:`connectivity_pattern`). Exact for boolean algebra — a superset of the
numerical pattern, which is what coloring/decompression need.

#### merge\_csr\_patterns

```python
def merge_csr_patterns(pattern_a, pattern_b) -> dict
```

Union of two CSR patterns plus the maps to assemble/transpose on it.

Returns a dict with the merged ``indptr``/``indices`` (int32 JAX arrays),
``nnz``, ``shape``, data-slot maps ``slots_a``/``slots_b`` (aligned with each
input pattern&#x27;s CSR order), and transpose maps ``T_perm``/``T_indptr``/
``T_indices`` for :func:``8.

#### sparse\_jacobian\_fn

```python
def sparse_jacobian_fn(f: Callable,
                       x_sample=None,
                       pattern=None,
                       *,
                       mode=None) -> Tuple[Callable, sp.csr_matrix]
```

Sparse Jacobian of ``f`` with a fixed structure.

Detects the sparsity from ``f``/``x_sample`` (or uses the given ``pattern``
superset), colors it, and returns ``(jac_fn, pattern_csr)`` where
``jac_fn(x) -&gt; CSRMatrix`` runs one JVP/VJP per color (jit-safe, fixed
structure). Cost per call: ``num_colors`` AD passes of ``f``.

#### parametric\_sparse\_jacobian\_fn

```python
def parametric_sparse_jacobian_fn(f: Callable,
                                  x_sample,
                                  p_sample,
                                  *,
                                  mode=None) -> Tuple[Callable, sp.csr_matrix]
```

Sparse Jacobian in ``x`` of ``f(x, p)``, with ``p`` a runtime argument.

Like :func:`sparse_jacobian_fn`, but the returned ``jac_fn(x, p)`` takes the
parameters ``p`` (any pytree) at call time, so a jitted caller does not bake
them in. The sparsity is detected once from ``f(·, p_sample)``; asdex
analyses the program structurally, so the pattern does not depend on the
values of ``p``.

#### sparse\_hessian\_fn

```python
def sparse_hessian_fn(f: Callable,
                      x_sample=None,
                      pattern=None,
                      *,
                      mode=None,
                      symmetric=True) -> Tuple[Callable, sp.csr_matrix]
```

Sparse Hessian of scalar ``f`` with a fixed structure.

Star (symmetric) coloring + one HVP per color. Returns
``(hess_fn, pattern_csr)`` with ``hess_fn(x) -&gt; CSRMatrix``. Intended e.g.
for design-space Hessians ``d²J/dρ²`` in second-order topology
optimization, where the pattern is the filter-stencil overlap.

#### operator\_assembler

```python
def operator_assembler(pattern, *, mode="fwd") -> Callable
```

Assembler for LINEAR operators known only through their matvec.

Colors ``pattern`` once; the returned ``assemble(matvec) -&gt; CSRMatrix``
materializes any linear operator with that sparsity using ``num_colors``
matvec probes (colored JVPs at 0). Used for the reduced periodic operator
``PᵀJP``, whose action exists matrix-free but whose assembled form is
needed for direct/AMG solves.

#### galerkin\_slot\_map

```python
def galerkin_slot_map(P, indptr, indices, pattern=None) -> dict
```

Fixed map from the data of a CSR matrix ``J`` (pattern ``indptr`` /
``indices``) to the data of ``PᵀJP``, built once on the host.

Every reduced entry is a fixed linear combination of the entries of ``J``::

    (PᵀJP)[a, b] = Σ_{`(i, j) ∈ J`} P[i, a] · J[i, j] · P[j, b]

so the product at any ``J`` is a gather of ``J.data``, a scale, and a
segmented sum: :func:``4, pure JAX (``jax.jit``-able, runs on
the device). The number of terms is ``Σ_(i,j) nnz(P[i]) · nnz(P[j])``,
about ``nnz(J)`` times a small factor for a periodic ``P`` with
macroscopic strains (a paired node&#x27;s row of ``P`` holds its master and the
strains acting on the offset). ``pattern`` (default: the exact pattern of
the product) may be any superset.

Returns a dict of host arrays and sizes, consumed by :func:``4.

#### galerkin\_device\_arrays

```python
def galerkin_device_arrays(maps) -> dict
```

The arrays of a :func:`galerkin_slot_map` on the device, to pass to
:func:`galerkin_apply` as a (jit) *argument*: closed over by a jitted
function they would be compiled in as constants, nnz-sized.

#### galerkin\_apply

```python
def galerkin_apply(data, maps, arrays=None) -> CSRMatrix
```

``PᵀJP`` from ``J.data`` and a :func:`galerkin_slot_map` (pure JAX).

``arrays`` (default: taken from ``maps``) are the map&#x27;s arrays, e.g.
:func:`galerkin_device_arrays` passed into a jitted caller as an argument.

#### galerkin\_assembler

```python
def galerkin_assembler(P,
                       problem,
                       pattern=None,
                       *,
                       symmetric: bool = True) -> Callable
```

Assembler of the reduced operator ``PᵀJP`` from the assembled ``J``.

Returns ``assemble(sol, traced_params, bc, ts=None) -&gt; CSRMatrix`` on
``pattern`` (default: :func:`reduced_operator_pattern` of ``P`` and the mesh
connectivity): feax assembles the BC-applied tangent ``J`` in CSR form and
the product is a fixed gather/segment-sum of its data
(:func:``3) on the device. Call it eagerly: the assembly
and the product are compiled with their nnz-sized maps as arguments (under
an outer ``jax.jit`` it still works, the maps then compiled in as constants).

The alternative, :func:``6, probes the matrix-free action
with one matvec per color, and a coloring needs at least as many colors as
the widest row of the pattern. That is the mesh connectivity for a plain
periodic ``P`` (some tens to a hundred), but a ``P`` with a dense column —
a macroscopic strain shared by every paired node — couples that dof to
thousands of others, and probing becomes thousands of matvecs. The product
costs one assembly whatever the pattern.

#### reduced\_assembler

```python
def reduced_assembler(P, problem, *, symmetric: bool = True) -> Callable
```

``assemble(matvec, sol, traced_params, bc, ts) -&gt; CSRMatrix`` of the reduced
operator ``PᵀJP`` at ``sol``, by whichever of colored probing of ``matvec``
(:func:`operator_assembler`) and the product of the assembled ``J``
(:func:``1) suits the pattern: see the latter. Both are
pure JAX; ``traceable`` says whether callers should trace it into their own
jit (probing) or call it eagerly (the product: its maps are arguments of its
own compiled kernels, not constants of the caller&#x27;s).

#### verify\_jacobian\_pattern

```python
def verify_jacobian_pattern(problem, traced_params, ts=None) -> dict
```

Check feax&#x27;s hand-built CSR pattern against detection on the residual.

Detects the true Jacobian sparsity of the assembled (bulk, no-BC) residual
via asdex and compares with :func:`connectivity_pattern`. Soundness requires
``detected ⊆ connectivity``; ``coverage`` reports how much of the
connectivity pattern is actually used (element blocks may hold structural
zeros). Returns ``dict(ok, num_detected, num_pattern, num_missing,
coverage)``.

#### verify\_tangent

```python
def verify_tangent(K,
                   residual: Callable,
                   u,
                   *,
                   projection=None,
                   bc=None,
                   num_vectors: int = 3,
                   seed: int = 0,
                   rtol: float = 1e-8) -> dict
```

Check an assembled tangent against the directional derivative of the residual.

``K`` (a :class:`~feax.csr.CSRMatrix`, or anything with ``K @ v``) is the
tangent at ``u`` of ``residual(u)`` (full dof vector, no BCs applied). With
``bc`` its Dirichlet rows and columns are identity (symmetric
elimination); with ``projection`` ``P`` it is the reduced ``PᵀK_bcP``. The
reference action is the JVP of ``residual`` under the same convention::

    v ↦ Pᵀ (f ⊙ J(f ⊙ Pv) + (1 - f) ⊙ Pv),   f = 0 on the Dirichlet rows

so a hand-assembled tangent — of a problem feax does not assemble itself
— is tested without forming the dense matrix. For random vectors ``v``,
``w`` it reports the relative action error ``|Kv - J v| / |J v|`` and the
symmetry defect ``|wᵀKv - vᵀKw| / (|K v| |w|)`` (the latter meaningful for
an energy&#x27;s tangent). Companion of :func:`~feax.csr.CSRMatrix`7.

Returns ``dict(ok, action_error, symmetry_error)``; ``ok`` when the action
error is below ``rtol``.

