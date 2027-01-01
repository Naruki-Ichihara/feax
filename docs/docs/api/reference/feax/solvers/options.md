---
sidebar_label: options
title: feax.solvers.options
---

Solver configuration options for FEAX finite element framework.

This module provides configuration dataclasses and enums for controlling
solver behavior, including linear solver selection, tolerances, and
CUDA-specific options.

## Backend Objects

```python
class Backend(Enum)
```

JAX compute backend.

#### CUDA

JAX reports GPU as &quot;gpu&quot;; we expose it as CUDA

#### detect\_backend

```python
def detect_backend() -> Backend
```

Detect the active JAX backend.

Returns
-------
Backend
    Backend.CUDA if a CUDA device is active, Backend.CPU otherwise.

#### is\_cuda

```python
def is_cuda() -> bool
```

Check if the active backend is CUDA.

#### is\_cpu

```python
def is_cpu() -> bool
```

Check if the active backend is CPU.

#### has\_cudss

```python
def has_cudss() -> bool
```

Check if the cuDSS direct solver is available.

Requires CUDA backend and the ``feax-cudss`` package (``feax[cuda13]``).

#### has\_spsolve

```python
def has_spsolve() -> bool
```

Check if JAX&#x27;s experimental spsolve is available.

Only supported on the CPU backend.

#### detect\_available\_solver\_backends

```python
def detect_available_solver_backends(solver: str = "auto") -> tuple[str, ...]
```

Detect available direct solvers for the current runtime.

Parameters
----------
- **solver** (*str, default &quot;auto&quot;*): - &quot;auto&quot;: return all available direct solvers. - specific solver: return that solver if available, otherwise raise.


## MatrixProperty Objects

```python
class MatrixProperty(Enum)
```

Algebraic properties of the system matrix.

Used by auto solver selection to choose the best algorithm.

- GENERAL: No special structure (LU / GMRES)
- SYMMETRIC: Symmetric A = A^T (LDLT / BICGSTAB)
- SPD: Symmetric Positive Definite (Cholesky / CG)

#### view

```python
def view()
```

Return the recommended MatrixView for this property.

Returns
-------
MatrixView
    GENERAL → FULL, SYMMETRIC/SPD → UPPER.

#### detect\_matrix\_property

```python
def detect_matrix_property(A,
                           sym_tol: float = 1e-8,
                           matrix_view=None) -> MatrixProperty
```

Detect matrix property from an assembled sparse matrix.

Performs numerical checks on the matrix:
1. Symmetry: compares ``A @ x`` vs ``A^T @ x`` for a random vector.
   Skipped when ``matrix_view`` is UPPER or LOWER (the matrix is
   symmetric by construction).
2. Positive definiteness (heuristic): checks that all diagonal entries
   are positive, which is a necessary condition for SPD.

Parameters
----------
- **A** (*BCOO sparse matrix or feax.csr.CSRMatrix*): The assembled system matrix. Both the legacy BCOO Jacobian and the CSR-direct :class:`~feax.csr.CSRMatrix` are accepted (the symmetry check uses ``A @ x`` / ``A.T @ x``, supported by both).
- **sym_tol** (*float, default 1e-8*): Relative tolerance for the symmetry check.
- **matrix_view** (*MatrixView, optional*): Storage format of the matrix.  When UPPER or LOWER, the matrix stores only one triangular half and is symmetric by definition, so the symmetry check is skipped.


Returns
-------
MatrixProperty
    SPD if symmetric with all-positive diagonal,
    SYMMETRIC if symmetric but diagonal has non-positive entries,
    GENERAL otherwise.

Notes
-----
The diagonal positivity test is a necessary but not sufficient
condition for positive definiteness.  For FEM stiffness matrices
from well-posed problems this is a reliable indicator.

## CUDSSMatrixType Objects

```python
class CUDSSMatrixType(Enum)
```

Matrix type for cuDSS solver.

Determines which factorization method cuDSS will use internally.

#### GENERAL

Non-symmetric matrix (uses LU factorization)

#### SYMMETRIC

Symmetric matrix (uses LDLT factorization)

#### HERMITIAN

Hermitian matrix (uses LDLT for complex)

#### SPD

Symmetric Positive Definite (uses Cholesky factorization)

#### HPD

Hermitian Positive Definite (uses Cholesky for complex)

## CUDSSMatrixView Objects

```python
class CUDSSMatrixView(Enum)
```

Matrix view (which portion of matrix is provided) for cuDSS solver.

#### FULL

Full matrix provided

#### UPPER

Upper triangular portion only

#### LOWER

Lower triangular portion only

## CUDSSOptions Objects

```python
@dataclass(frozen=True)
class CUDSSOptions()
```

Options specific to the NVIDIA cuDSS direct solver.

cuDSS matrix configuration is defined by two orthogonal properties:
1) Matrix Type (algebraic structure determining factorization method)
2) Matrix View (which triangular portion is provided)

Parameters
----------
- **matrix_type** (*CUDSSMatrixType or str or int, default SYMMETRIC*): Matrix type determining factorization method: - GENERAL: Non-symmetric (uses LU factorization) - SYMMETRIC: Symmetric indefinite (uses LDLT factorization) - HERMITIAN: Hermitian indefinite (uses LDLT for complex) - SPD: Symmetric Positive Definite (uses Cholesky factorization) - HPD: Hermitian Positive Definite (uses Cholesky for complex)
- **matrix_view** (*CUDSSMatrixView or str or int, default FULL*): Which portion of the matrix is provided: - FULL: All entries provided - UPPER: Upper triangular portion only - LOWER: Lower triangular portion only
- **device_id** (*int, default 0*): CUDA device ID to use. With ``devices``, the device that holds the matrix and the right-hand sides; it must be one of ``devices`` (the first of them is taken when it is not).
- **devices** (*tuple of int, optional*): GPU ordinals for cuDSS multi-GPU (MG) mode, e.g. ``(0, 1, 2, 3)``: one process factorizes and solves the system across these GPUs, so a mesh whose factors do not fit on one GPU still solves directly, on any mesh feax assembles (unstructured TET/HEX included). The adjoint reuses the same path, so ``jax.grad`` through the solve runs across the GPUs too. ``None`` (default) is the ordinary single-GPU path; a one-device tuple runs MG mode on that one GPU (feax-cudss includes MG mode); MG phases are synchronous, and cuDSS&#x27;s &quot;btf_colamd&quot; / &quot;colamd&quot; reorderings are unavailable there.
- **factor_precision** (*{`&quot;float64&quot;, &quot;float32&quot;`}, default &quot;float64&quot;*): Precision of the cuDSS factorization. ``&quot;float32&quot;`` factorizes an fp32 copy of the (fp64) matrix and refines every solve in fp64, ``x += M(b - A x)`` with ``M`` the fp32 solve, until the relative residual is below ``refine_tol``: the solution keeps fp64 accuracy while the factors take half the memory, and the factorization runs at fp32 speed (on a GPU with few fp64 units, such as the GB10, several times faster). Each correction costs one fp32 triangular solve and one fp64 SpMV; a well-conditioned elasticity matrix needs 3 to 5. A matrix whose condition number approaches 1/eps_fp32 (about 1e7) refines slowly or not at all: feax then logs a warning, and ``&quot;float64&quot;`` is the choice for it.
- **refine_tol** (*float, default 1e-10*): Relative residual ``|b - A x| / |b|`` the fp64 refinement stops at (``factor_precision=&quot;float32&quot;`` only).
- **refine_maxiter** (*int, default 30*): Most refinement corrections per solve (``factor_precision=&quot;float32&quot;`` only).


Examples
--------
```python
>>> # Using enums (recommended)
>>> opts = CUDSSOptions(
...     matrix_type=CUDSSMatrixType.SPD,
...     matrix_view=CUDSSMatrixView.FULL
... )
>>>
>>> # Using strings (convenient)
>>> opts = CUDSSOptions(matrix_type=&quot;SPD&quot;, matrix_view=&quot;FULL&quot;)
>>>
>>> # Using integers (backward compatible)
>>> opts = CUDSSOptions(matrix_type=3, matrix_view=0)
>>>
>>> # fp32 factorization, fp64 accuracy by refinement
>>> opts = CUDSSOptions(factor_precision=&quot;float32&quot;)
```

Notes
-----
Typical combinations:
- General sparse: matrix_type=GENERAL, matrix_view=FULL
- Symmetric: matrix_type=SYMMETRIC, matrix_view=FULL
- SPD (Cholesky): matrix_type=SPD, matrix_view=FULL

For GENERAL matrices, cuDSS treats the view as FULL (the view setting is
effectively ignored).

With symmetric elimination (default in FEAX), matrix_view should always be FULL
since both upper and lower triangular portions are modified.

#### \_\_post\_init\_\_

```python
def __post_init__()
```

Validate and convert matrix_type and matrix_view to enums if needed.

#### factor\_kwargs

```python
@property
def factor_kwargs() -> dict
```

Precision keywords of :func:`feax.solvers._cudss_compat.factorize`.

#### mtype\_id

```python
@property
def mtype_id() -> int
```

Get matrix type as integer ID for cuDSS.

#### mview\_id

```python
@property
def mview_id() -> int
```

Get matrix view as integer ID for cuDSS.

## SKSPARSEOptions Objects

```python
@dataclass(frozen=True)
class SKSPARSEOptions()
```

Options for host-side sparse direct solvers.

These options are shared by the CPU direct solver backends. Some fields
apply to all host-callback solvers, while others are backend-specific.

Parameters
----------
- **vmap_method** (*str, default &quot;broadcast_all&quot;*): JAX ``pure_callback`` vmap behavior. Supported values: ``&quot;expand_dims&quot;``, ``&quot;sequential&quot;``, or ``&quot;broadcast_all&quot;``. Used by ``spsolve``, ``umfpack``, and ``cholmod``.
- **order** (*str default &quot;amd&quot;*): CHOLMOD ordering strategy. Supported values: ``&quot;default&quot;``, ``&quot;best&quot;``, ``&quot;metis&quot;``, ``&quot;nesdis&quot;``, ``&quot;amd&quot;``, ``&quot;colamd&quot;``, ``&quot;postordered&quot;``, ``&quot;natural&quot;``, or ``None``.
- **lower** (*bool, default False*): Whether CHOLMOD should use lower-triangular input.


## AbstractSolverOptions Objects

```python
@dataclass(frozen=True)
class AbstractSolverOptions()
```

Base class for all solver option types.

Common parameters shared by DirectSolverOptions,
KrylovSolverOptions, and SolverOptions.

Parameters
----------
- **verbose** (*bool, default False*): Whether to print solver diagnostics.
- **check_convergence** (*bool, default False*): Whether to verify solution by checking residual norm.
- **convergence_threshold** (*float, default 0.1*): Maximum allowable relative residual for convergence check. Only used when check_convergence=True.


#### uses\_x0

```python
def uses_x0() -> bool
```

Whether this solver family consumes an initial iterate ``x0``.

## NewtonOptions Objects

```python
@dataclass(frozen=True)
class NewtonOptions()
```

Configuration for Newton nonlinear iteration and line search.

Parameters
----------
- **tol** (*float, default 1e-6*): Absolute tolerance for residual norm.
- **rel_tol** (*float, default 1e-8*): Relative tolerance for residual norm.
- **max_iter** (*int, default 100*): Maximum Newton iterations.
- **line_search_max_backtracks** (*int, default 30*): Maximum Armijo backtracking steps.
- **line_search_c1** (*float, default 1e-4*): Armijo sufficient decrease constant.
- **line_search_rho** (*float, default 0.5*): Backtracking shrink factor (alpha *= rho).
- **raise_on_line_search_failure** (*bool, default True*): Raise :class:`NewtonLineSearchError` when the Armijo backtracking exhausts ``line_search_max_backtracks`` without finding a descent step (effectively ``alpha → 0``).  A failed line search indicates the proposed Newton direction is not a descent direction — almost always a sign of a bug elsewhere (e.g. an inconsistent Jacobian or a wrong linear-solve result), so failing loudly is the safer default.  Enforced by the unified callback Newton solver (the iteration runs as a host loop, so the error surfaces normally).
- **line_search** (*bool, default True*): Backtrack along the Newton step until the residual norm decreases. ``False`` takes every full step (stopping only if the residual turns non-finite or ``max_iter`` is reached). Use it with a tangent that is not the exact derivative, such as the secant stiffness of ``CohesiveInterface.create_damage_fns(..., tangent=&quot;secant&quot;)``: such an iteration converges but its residual norm need not fall at every step, so the backtracking would stop it early. Honored by the solvers built with ``extra_residual_fn`` (assembled and matrix-free paths).
- **verbose** (*bool, default False*): Print the residual norm at each Newton iteration. Emitted with ``jax.debug.print`` so it works inside the traced ``lax.while_loop`` (and under ``jax.jit`` / ``jax.vmap``). This is independent of the *linear* solver&#x27;s ``verbose`` (``DirectSolverOptions`` / ``KrylovSolverOptions``), which controls linear-solve diagnostics.


## SolverOptions Objects

```python
@dataclass(frozen=True)
class SolverOptions(AbstractSolverOptions)
```

Deprecated legacy solver options.

This class is intentionally disabled.  It previously mixed linear solver
configuration and Newton controls in one object, which made solver-path
behavior difficult to reason about and maintain.

Use the new option classes instead:

- ``DirectSolverOptions`` for direct linear solvers
- ``KrylovSolverOptions`` for iterative linear solvers

Newton/mode-specific options are being migrated separately.

Parameters
----------
- **tol** (*float, default 1e-6*): Absolute tolerance for residual vector (l2 norm)
- **rel_tol** (*float, default 1e-8*): Relative tolerance for residual vector (l2 norm)
- **max_iter** (*int, default 100*): Maximum number of Newton iterations
- **linear_solver** (*str, optional*): Linear solver type. If not specified, automatically selects based on backend: - GPU backend: &quot;cudss&quot; (cuDSS direct solver, requires CUDA) - CPU backend: &quot;cg&quot; (Conjugate Gradient, JAX-native) Manual options: &quot;cg&quot;, &quot;bicgstab&quot;, &quot;gmres&quot;, &quot;spsolve&quot;, &quot;cudss&quot;
- **linear_solver_tol** (*float, default 1e-10*): Tolerance for linear solver
- **linear_solver_atol** (*float, default 1e-10*): Absolute tolerance for linear solver
- **linear_solver_maxiter** (*int, default 10000*): Maximum iterations for linear solver
- **linear_solver_x0_fn** (*callable, optional*): Custom function to compute initial guess: f(current_sol) -&gt; x0
- **cudss_options** (*CUDSSOptions, optional*): CuDSS-specific options (mtype_id, mview_id, device_id)
- **line_search_max_backtracks** (*int, default 30*): Maximum number of backtracking steps in Armijo line search
- **line_search_c1** (*float, default 1e-4*): Armijo constant for sufficient decrease condition
- **line_search_rho** (*float, default 0.5*): Backtracking factor for line search (alpha *= rho each iteration)


#### linear\_solver

Auto-detected based on backend if not specified

#### linear\_solver\_x0\_fn

Function to compute initial guess: f(current_sol) -&gt; x0

#### cudss\_options

Will be set to default in __post_init__

## DirectSolverOptions Objects

```python
@dataclass(frozen=True)
class DirectSolverOptions(AbstractSolverOptions)
```

Configuration for direct linear solvers.

Parameters
----------
- **solver** (*str, default &quot;auto&quot;*): Direct solver algorithm: - &quot;auto&quot;: Automatically selected based on backend and matrix property   (CUDA -&gt; cudss, CPU SPD -&gt; cholmod, otherwise umfpack).   Resolved at create_solver time. - &quot;cudss&quot;: NVIDIA cuDSS direct solver (GPU only) - &quot;spsolve&quot;: sparse direct solve via SciPy callback (CPU host) - &quot;umfpack&quot;: sparse direct solve via scikit-sparse UMFPACK (CPU host) - &quot;cholmod&quot;: CHOLMOD sparse Cholesky via scikit-sparse (SPD)
- **cudss_options** (*CUDSSOptions, optional*): cuDSS-specific configuration. Only used when solver=&quot;cudss&quot;. Auto-configured when solver=&quot;auto&quot; and backend is CUDA.
- **sksparse_options** (*SKSPARSEOptions, optional*): Host-side direct solver configuration shared by ``spsolve``, ``umfpack``, and ``cholmod``.
- **prewarm** (*bool, default True*): Whether ``create_solver`` factorizes a sample Jacobian before returning, so the direct backend&#x27;s first-call initialization happens outside any JAX trace.


#### uses\_x0

```python
def uses_x0() -> bool
```

Direct solvers do not consume an initial iterate.

#### resolve\_direct\_solver

```python
def resolve_direct_solver(options: DirectSolverOptions,
                          matrix_property: MatrixProperty,
                          matrix_view: MatrixView) -> DirectSolverOptions
```

Resolve &quot;auto&quot; to a concrete direct solver based on backend and matrix property.

The selection follows a priority order inspired by COMSOL&#x27;s solver
guidelines, with cuDSS given highest priority on GPU:

**GPU (CUDA backend)**::

    cuDSS  (always — matrix type adjusted to SPD/SYMMETRIC/GENERAL)

**CPU backend, SPD matrix**::

    cholmod  →  umfpack  →  spsolve
    (Cholesky)  (LU)        (SciPy LU)

**CPU backend, SYMMETRIC or GENERAL matrix**::

    umfpack  →  spsolve
    (LU)        (SciPy LU)

Parameters
----------
- **options** (*DirectSolverOptions*): Options with solver possibly set to &quot;auto&quot;.
- **matrix_property** (*MatrixProperty*): Detected matrix property (SPD, SYMMETRIC, GENERAL).
- **matrix_view** (*MatrixView*): Problem&#x27;s matrix storage format. Used to fill backend defaults when corresponding option fields are not explicitly set.


Returns
-------
DirectSolverOptions
    Options with solver resolved to a concrete algorithm.

## KrylovSolverOptions Objects

```python
@dataclass(frozen=True)
class KrylovSolverOptions(AbstractSolverOptions)
```

Configuration for iterative linear solvers (cg, bicgstab, gmres).

Parameters
----------
- **solver** (*str, default &quot;auto&quot;*): Iterative solver algorithm: - &quot;auto&quot;: Automatically selected based on matrix property.   SPD -&gt; cg, SYMMETRIC -&gt; bicgstab, GENERAL -&gt; gmres.   Resolved at create_solver time. - &quot;cg&quot;: Conjugate Gradient (for SPD matrices) - &quot;bicgstab&quot;: BiCGSTAB (for symmetric/general matrices) - &quot;gmres&quot;: GMRES (for general matrices)
- **tol** (*float, default 1e-10*): Relative tolerance for the iterative solver.
- **atol** (*float, default 1e-10*): Absolute tolerance for the iterative solver.
- **maxiter** (*int, default 10000*): Maximum number of iterations.
- **restart** (*int, optional*): Restart parameter for GMRES. Only used when solver=&#x27;gmres&#x27;. If None, 20 (the hybrid Newton-Krylov path of ``extra_residual_fn`` uses min(200, n), n the system size).
- **x0_fn** (*callable, optional*): Custom function to compute initial guess: f(current_sol) -&gt; x0.
- **operator** (*str, default &quot;auto&quot;*): How the Krylov method multiplies by the operator: - &quot;matfree&quot;: the matrix-free matvec (a residual JVP); nothing assembled. - &quot;assembled&quot;: the assembled CSR values, laid out as ELL for patterns   with near-uniform rows (one gather and a row sum per product). The   fastest product, at the cost of one assembly and the matrix in memory. - &quot;auto&quot;: &quot;assembled&quot; when the values exist anyway (a preconditioner   such as :func:`feax.jacobi` assembled them), else &quot;matfree&quot;.


Notes
-----
The preconditioner is not an option: pass it to :func:`feax.create_solver`
as ``preconditioner=`` (e.g. :func:`feax.jacobi`, :func:`feax.amg`, or any
``preconditioner(op) -&gt; M`` callable); see :mod:``0.

#### uses\_x0

```python
def uses_x0() -> bool
```

Iterative solvers consume an initial iterate.

#### resolve\_iterative\_solver

```python
def resolve_iterative_solver(
        options: KrylovSolverOptions,
        matrix_property: MatrixProperty) -> KrylovSolverOptions
```

Resolve &quot;auto&quot; to a concrete iterative solver based on matrix property.

Selection mapping::

    SPD       →  cg        (Conjugate Gradient — optimal for SPD)
    SYMMETRIC →  bicgstab  (no symmetry exploitation, but robust)
    GENERAL   →  gmres     (general-purpose Krylov method)

Parameters
----------
- **options** (*KrylovSolverOptions*): Options with solver possibly set to &quot;auto&quot;.
- **matrix_property** (*MatrixProperty*): Detected matrix property (SPD, SYMMETRIC, GENERAL).


Returns
-------
KrylovSolverOptions
    Options with solver resolved to a concrete algorithm.
    If solver != &quot;auto&quot;, returns the input unchanged.

## AMGSolverOptions Objects

```python
class AMGSolverOptions()
```

Removed. AMG is a preconditioner, not a solver option.

Build it with :func:`feax.amg` (configured by :class:`feax.AMGOptions`) and
pass it to :func:`feax.create_solver` together with the outer Krylov
settings::

    P = fe.amg(problem, bc, tp, fe.AMGOptions(near_nullspace=&quot;rigid_body&quot;))
    solver = fe.create_solver(problem, bc, fe.KrylovSolverOptions(solver=&quot;cg&quot;, tol=1e-8),
                              preconditioner=P, ...)

