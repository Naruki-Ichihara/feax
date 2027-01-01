"""
Solver configuration options for FEAX finite element framework.

This module provides configuration dataclasses and enums for controlling
solver behavior, including linear solver selection, tolerances, and
CUDA-specific options.
"""

import logging
from dataclasses import dataclass, replace
from enum import Enum
from typing import Callable, Optional, Tuple, Union
from ..problem import MatrixView

import jax

logger = logging.getLogger(__name__)


# ============================================================================
# Backend Detection
# ============================================================================

class Backend(Enum):
    """JAX compute backend."""
    CPU = "cpu"
    CUDA = "gpu"  # JAX reports GPU as "gpu"; we expose it as CUDA


def detect_backend() -> Backend:
    """Detect the active JAX backend.

    Returns
    -------
    Backend
        Backend.CUDA if a CUDA device is active, Backend.CPU otherwise.
    """
    return Backend(jax.default_backend())


def is_cuda() -> bool:
    """Check if the active backend is CUDA."""
    return detect_backend() == Backend.CUDA


def is_cpu() -> bool:
    """Check if the active backend is CPU."""
    return detect_backend() == Backend.CPU


def has_cudss() -> bool:
    """Check if the cuDSS direct solver is available.

    Requires CUDA backend and the ``feax-cudss`` package (``feax[cuda13]``).
    """
    if not is_cuda():
        return False
    try:
        import feax.solvers._cudss_compat  # noqa: F401  (feax-cudss)
        return True
    except ImportError:
        return False


def has_spsolve() -> bool:
    """Check if JAX's experimental spsolve is available.

    Only supported on the CPU backend.
    """
    return is_cpu()


def detect_available_solver_backends(solver: str = "auto") -> tuple[str, ...]:
    """Detect available direct solvers for the current runtime.

    Parameters
    ----------
    solver : str, default "auto"
        - "auto": return all available direct solvers.
        - specific solver: return that solver if available, otherwise raise.
    """
    backend = jax.default_backend()

    def _has_cudss() -> bool:
        if backend != "gpu":
            return False
        try:
            import feax.solvers._cudss_compat  # noqa: F401  (feax-cudss)
            return True
        except Exception:
            return False

    def _has_cholmod() -> bool:
        if backend != "cpu":
            return False
        try:
            from sksparse import cholmod as _cholmod  # noqa: F401
            return True
        except Exception:
            return False

    def _has_umfpack() -> bool:
        if backend != "cpu":
            return False
        try:
            from sksparse import umfpack as _umfpack  # noqa: F401
            return True
        except Exception:
            return False

    if solver != "auto":
        if solver == "spsolve":
            if backend != "cpu":
                raise RuntimeError("spsolve is only enabled on the CPU")
            return ("spsolve",)
        if solver == "cudss":
            if backend != "gpu":
                raise RuntimeError(
                    "the cuDSS solver (feax-cudss) is only enabled on the GPU"
                )
            if not _has_cudss():
                raise RuntimeError('feax-cudss is not installed: pip install "feax[cuda13]"')
            return ("cudss",)
        if solver == "cholmod":
            if backend != "cpu":
                raise RuntimeError("cholmod is only enabled on the CPU")
            if not _has_cholmod():
                raise RuntimeError(
                    "sksparse is not installed. Install with: pip install feax[sksparse]"
                )
            return ("cholmod",)
        if solver == "umfpack":
            if backend != "cpu":
                raise RuntimeError("umfpack is only enabled on the CPU")
            if not _has_umfpack():
                raise RuntimeError(
                    "sksparse is not installed. Install with: pip install feax[sksparse]"
                )
            return ("umfpack",)
        raise ValueError(
            f"Unknown direct solver '{solver}'. "
            "Choose from ('auto', 'cudss', 'spsolve', 'umfpack', 'cholmod')"
        )

    available_solvers = {"spsolve"} if backend == "cpu" else set()
    if _has_cudss():
        available_solvers.add("cudss")
    if _has_cholmod():
        available_solvers.add("cholmod")
    if _has_umfpack():
        available_solvers.add("umfpack")

    return tuple(sorted(available_solvers))


# ============================================================================
# Matrix Property Detection
# ============================================================================

class MatrixProperty(Enum):
    """Algebraic properties of the system matrix.

    Used by auto solver selection to choose the best algorithm.

    - GENERAL: No special structure (LU / GMRES)
    - SYMMETRIC: Symmetric A = A^T (LDLT / BICGSTAB)
    - SPD: Symmetric Positive Definite (Cholesky / CG)
    """
    GENERAL = "general"
    SYMMETRIC = "symmetric"
    SPD = "spd"

    def view(self):
        """Return the recommended MatrixView for this property.

        Returns
        -------
        MatrixView
            GENERAL → FULL, SYMMETRIC/SPD → UPPER.
        """
        from ..problem import MatrixView

        if self in (MatrixProperty.SYMMETRIC, MatrixProperty.SPD):
            return MatrixView.UPPER
        return MatrixView.FULL


def detect_matrix_property(A, sym_tol: float = 1e-8, matrix_view=None) -> MatrixProperty:
    """Detect matrix property from an assembled sparse matrix.

    Performs numerical checks on the matrix:
    1. Symmetry: compares ``A @ x`` vs ``A^T @ x`` for a random vector.
       Skipped when ``matrix_view`` is UPPER or LOWER (the matrix is
       symmetric by construction).
    2. Positive definiteness (heuristic): checks that all diagonal entries
       are positive, which is a necessary condition for SPD.

    Parameters
    ----------
    A : BCOO sparse matrix or feax.csr.CSRMatrix
        The assembled system matrix. Both the legacy BCOO Jacobian and the
        CSR-direct :class:`~feax.csr.CSRMatrix` are accepted (the symmetry check
        uses ``A @ x`` / ``A.T @ x``, supported by both).
    sym_tol : float, default 1e-8
        Relative tolerance for the symmetry check.
    matrix_view : MatrixView, optional
        Storage format of the matrix.  When UPPER or LOWER, the matrix
        stores only one triangular half and is symmetric by definition,
        so the symmetry check is skipped.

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
    """
    import jax.numpy as np

    from ..problem import MatrixView

    # UPPER/LOWER storage implies symmetry by construction
    if matrix_view in (MatrixView.UPPER, MatrixView.LOWER):
        is_symmetric = True
    else:
        # --- symmetry check via random matvec ---
        key = jax.random.PRNGKey(42)
        x = jax.random.normal(key, (A.shape[1],), dtype=A.dtype)
        Ax = A @ x
        ATx = A.T @ x
        sym_err = np.linalg.norm(Ax - ATx) / (np.linalg.norm(Ax) + 1e-30)
        is_symmetric = bool(sym_err < sym_tol)

    if not is_symmetric:
        return MatrixProperty.GENERAL

    # --- SPD heuristic: diagonal positivity ---
    n = A.shape[0]
    from ..csr import CSRMatrix
    if isinstance(A, CSRMatrix):
        diag = A.diagonal()
    else:
        # BCOO: 2-D (row, col) indices.
        diag_mask = A.indices[:, 0] == A.indices[:, 1]
        diag_idx = np.where(diag_mask, A.indices[:, 0], n)
        diag_val = np.where(diag_mask, A.data, 0.0)
        diag = np.zeros(n, dtype=A.dtype).at[diag_idx].add(diag_val)
    is_diag_positive = bool(np.all(diag > 0))

    if is_diag_positive:
        return MatrixProperty.SPD

    return MatrixProperty.SYMMETRIC


class CUDSSMatrixType(Enum):
    """Matrix type for cuDSS solver.

    Determines which factorization method cuDSS will use internally.
    """
    GENERAL = 0      # Non-symmetric matrix (uses LU factorization)
    SYMMETRIC = 1    # Symmetric matrix (uses LDLT factorization)
    HERMITIAN = 2    # Hermitian matrix (uses LDLT for complex)
    SPD = 3          # Symmetric Positive Definite (uses Cholesky factorization)
    HPD = 4          # Hermitian Positive Definite (uses Cholesky for complex)


class CUDSSMatrixView(Enum):
    """Matrix view (which portion of matrix is provided) for cuDSS solver."""
    FULL = 0   # Full matrix provided
    UPPER = 1  # Upper triangular portion only
    LOWER = 2  # Lower triangular portion only


@dataclass(frozen=True)
class CUDSSOptions:
    """Options specific to the NVIDIA cuDSS direct solver.

    cuDSS matrix configuration is defined by two orthogonal properties:
    1) Matrix Type (algebraic structure determining factorization method)
    2) Matrix View (which triangular portion is provided)

    Parameters
    ----------
    matrix_type : CUDSSMatrixType or str or int, default SYMMETRIC
        Matrix type determining factorization method:
        - GENERAL: Non-symmetric (uses LU factorization)
        - SYMMETRIC: Symmetric indefinite (uses LDLT factorization)
        - HERMITIAN: Hermitian indefinite (uses LDLT for complex)
        - SPD: Symmetric Positive Definite (uses Cholesky factorization)
        - HPD: Hermitian Positive Definite (uses Cholesky for complex)
    matrix_view : CUDSSMatrixView or str or int, default FULL
        Which portion of the matrix is provided:
        - FULL: All entries provided
        - UPPER: Upper triangular portion only
        - LOWER: Lower triangular portion only
    device_id : int, default 0
        CUDA device ID to use. With ``devices``, the device that holds the
        matrix and the right-hand sides; it must be one of ``devices`` (the
        first of them is taken when it is not).
    devices : tuple of int, optional
        GPU ordinals for cuDSS multi-GPU (MG) mode, e.g. ``(0, 1, 2, 3)``: one
        process factorizes and solves the system across these GPUs, so a mesh
        whose factors do not fit on one GPU still solves directly, on any mesh
        feax assembles (unstructured TET/HEX included). The adjoint reuses the
        same path, so ``jax.grad`` through the solve runs across the GPUs too.
        ``None`` (default) is the ordinary single-GPU path; a one-device tuple
        runs MG mode on that one GPU (feax-cudss includes MG mode);
        MG phases are synchronous, and cuDSS's "btf_colamd" / "colamd"
        reorderings are unavailable there.
    factor_precision : {"float64", "float32"}, default "float64"
        Precision of the cuDSS factorization. ``"float32"`` factorizes an fp32
        copy of the (fp64) matrix and refines every solve in fp64,
        ``x += M(b - A x)`` with ``M`` the fp32 solve, until the relative
        residual is below ``refine_tol``: the solution keeps fp64 accuracy
        while the factors take half the memory, and the factorization runs at
        fp32 speed (on a GPU with few fp64 units, such as the GB10, several
        times faster). Each correction costs one fp32 triangular solve and one
        fp64 SpMV; a well-conditioned elasticity matrix needs 3 to 5. A matrix
        whose condition number approaches 1/eps_fp32 (about 1e7) refines
        slowly or not at all: feax then logs a warning, and ``"float64"`` is
        the choice for it.
    refine_tol : float, default 1e-10
        Relative residual ``|b - A x| / |b|`` the fp64 refinement stops at
        (``factor_precision="float32"`` only).
    refine_maxiter : int, default 30
        Most refinement corrections per solve (``factor_precision="float32"``
        only).

    Examples
    --------
    >>> # Using enums (recommended)
    >>> opts = CUDSSOptions(
    ...     matrix_type=CUDSSMatrixType.SPD,
    ...     matrix_view=CUDSSMatrixView.FULL
    ... )
    >>>
    >>> # Using strings (convenient)
    >>> opts = CUDSSOptions(matrix_type="SPD", matrix_view="FULL")
    >>>
    >>> # Using integers (backward compatible)
    >>> opts = CUDSSOptions(matrix_type=3, matrix_view=0)
    >>>
    >>> # fp32 factorization, fp64 accuracy by refinement
    >>> opts = CUDSSOptions(factor_precision="float32")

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
    """

    matrix_type: Union[CUDSSMatrixType, str, int] = CUDSSMatrixType.SYMMETRIC
    matrix_view: Union[CUDSSMatrixView, str, int] = CUDSSMatrixView.FULL
    device_id: int = 0
    devices: Optional[Tuple[int, ...]] = None
    factor_precision: str = "float64"
    refine_tol: float = 1e-10
    refine_maxiter: int = 30

    def __post_init__(self):
        """Validate and convert matrix_type and matrix_view to enums if needed."""
        if self.factor_precision not in ("float64", "float32"):
            raise ValueError(
                "CUDSSOptions.factor_precision must be 'float64' or 'float32', "
                f"got {self.factor_precision!r}")
        if not self.refine_tol > 0:
            raise ValueError(f"CUDSSOptions.refine_tol must be > 0, got {self.refine_tol}")
        if int(self.refine_maxiter) < 0:
            raise ValueError(
                f"CUDSSOptions.refine_maxiter must be >= 0, got {self.refine_maxiter}")
        if self.devices is not None:
            devs = tuple(int(d) for d in self.devices)
            if not devs:
                raise ValueError("CUDSSOptions.devices: give at least one GPU ordinal, or None")
            if len(set(devs)) != len(devs):
                raise ValueError(f"CUDSSOptions.devices: repeated GPU ordinals in {devs}")
            object.__setattr__(self, 'devices', devs)
            if int(self.device_id) not in devs:
                object.__setattr__(self, 'device_id', devs[0])
        # Convert matrix_type to enum if string or int
        if isinstance(self.matrix_type, str):
            try:
                object.__setattr__(self, 'matrix_type', CUDSSMatrixType[self.matrix_type.upper()])
            except KeyError:
                raise ValueError(
                    f"Invalid matrix_type string: {self.matrix_type}. "
                    f"Valid options: {[t.name for t in CUDSSMatrixType]}"
                )
        elif isinstance(self.matrix_type, int):
            try:
                object.__setattr__(self, 'matrix_type', CUDSSMatrixType(self.matrix_type))
            except ValueError:
                raise ValueError(
                    f"Invalid matrix_type integer: {self.matrix_type}. "
                    f"Valid values: 0-4"
                )

        # Convert matrix_view to enum if string or int
        if isinstance(self.matrix_view, str):
            try:
                object.__setattr__(self, 'matrix_view', CUDSSMatrixView[self.matrix_view.upper()])
            except KeyError:
                raise ValueError(
                    f"Invalid matrix_view string: {self.matrix_view}. "
                    f"Valid options: {[v.name for v in CUDSSMatrixView]}"
                )
        elif isinstance(self.matrix_view, int):
            try:
                object.__setattr__(self, 'matrix_view', CUDSSMatrixView(self.matrix_view))
            except ValueError:
                raise ValueError(
                    f"Invalid matrix_view integer: {self.matrix_view}. "
                    f"Valid values: 0-2"
                )

        # Supported FEAX/cuDSS matrix type subset.
        if self.matrix_type not in (CUDSSMatrixType.GENERAL, CUDSSMatrixType.SYMMETRIC, CUDSSMatrixType.SPD):
            raise ValueError(
                "cudss_options.matrix_type must be GENERAL, SYMMETRIC, or SPD. "
                f"Got: {self.matrix_type.name}."
            )

        # Triangular storage is typically paired with symmetric/SPD factorizations.
        if self.matrix_view in (CUDSSMatrixView.UPPER, CUDSSMatrixView.LOWER):
            if self.matrix_type not in (CUDSSMatrixType.SYMMETRIC, CUDSSMatrixType.SPD):
                logger.warning(
                    f"Using matrix_view={self.matrix_view.name} with matrix_type={self.matrix_type.name}. "
                    "For best performance, use matrix_type=SYMMETRIC or SPD with triangular storage."
                )

    @property
    def factor_kwargs(self) -> dict:
        """Precision keywords of :func:`feax.solvers._cudss_compat.factorize`."""
        return dict(precision=self.factor_precision, refine_tol=float(self.refine_tol),
                    refine_maxiter=int(self.refine_maxiter))

    @property
    def mtype_id(self) -> int:
        """Get matrix type as integer ID for cuDSS."""
        return self.matrix_type.value

    @property
    def mview_id(self) -> int:
        """Get matrix view as integer ID for cuDSS."""
        return self.matrix_view.value


@dataclass(frozen=True)
class SKSPARSEOptions:
    """Options for host-side sparse direct solvers.

    These options are shared by the CPU direct solver backends. Some fields
    apply to all host-callback solvers, while others are backend-specific.

    Parameters
    ----------
    vmap_method : str, default "broadcast_all"
        JAX ``pure_callback`` vmap behavior. Supported values:
        ``"expand_dims"``, ``"sequential"``, or ``"broadcast_all"``.
        Used by ``spsolve``, ``umfpack``, and ``cholmod``.
    order : str default "amd"
        CHOLMOD ordering strategy. Supported values:
        ``"default"``, ``"best"``, ``"metis"``, ``"nesdis"``, ``"amd"``,
        ``"colamd"``, ``"postordered"``, ``"natural"``, or ``None``.
    lower : bool, default False
        Whether CHOLMOD should use lower-triangular input.
    """

    vmap_method: str = "broadcast_all"
    order: str = "amd"
    lower: bool = False

    def __post_init__(self):
        valid_orders = {"default", "best", "metis", "nesdis", "amd", "colamd", "postordered", "natural"}
        if self.order not in valid_orders:
            raise ValueError(
                f"Invalid sksparse order: {self.order}. "
                f"Choose from {sorted(x for x in valid_orders if x is not None)} or None."
            )
        valid_vmap_methods = {"expand_dims", "sequential", "broadcast_all"}
        if self.vmap_method not in valid_vmap_methods:
            raise ValueError(
                f"Invalid sksparse vmap_method: {self.vmap_method}. "
                f'Choose from {sorted(valid_vmap_methods)}.'
            )
        if self.lower not in (True, False):
            raise ValueError("sksparse_options.lower must be True or False")


@dataclass(frozen=True)
class AbstractSolverOptions:
    """Base class for all solver option types.

    Common parameters shared by DirectSolverOptions,
    KrylovSolverOptions, and SolverOptions.

    Parameters
    ----------
    verbose : bool, default False
        Whether to print solver diagnostics.
    check_convergence : bool, default False
        Whether to verify solution by checking residual norm.
    convergence_threshold : float, default 0.1
        Maximum allowable relative residual for convergence check.
        Only used when check_convergence=True.
    """
    verbose: bool = False
    check_convergence: bool = False
    convergence_threshold: float = 0.1

    def uses_x0(self) -> bool:
        """Whether this solver family consumes an initial iterate ``x0``."""
        raise NotImplementedError


@dataclass(frozen=True)
class NewtonOptions:
    """Configuration for Newton nonlinear iteration and line search.

    Parameters
    ----------
    tol : float, default 1e-6
        Absolute tolerance for residual norm.
    rel_tol : float, default 1e-8
        Relative tolerance for residual norm.
    max_iter : int, default 100
        Maximum Newton iterations.
    line_search_max_backtracks : int, default 30
        Maximum Armijo backtracking steps.
    line_search_c1 : float, default 1e-4
        Armijo sufficient decrease constant.
    line_search_rho : float, default 0.5
        Backtracking shrink factor (alpha *= rho).
    raise_on_line_search_failure : bool, default True
        Raise :class:`NewtonLineSearchError` when the Armijo backtracking
        exhausts ``line_search_max_backtracks`` without finding a descent
        step (effectively ``alpha → 0``).  A failed line search indicates
        the proposed Newton direction is not a descent direction — almost
        always a sign of a bug elsewhere (e.g. an inconsistent Jacobian
        or a wrong linear-solve result), so failing loudly is the safer
        default.  Enforced by the unified callback Newton solver (the
        iteration runs as a host loop, so the error surfaces normally).
    line_search : bool, default True
        Backtrack along the Newton step until the residual norm decreases.
        ``False`` takes every full step (stopping only if the residual turns
        non-finite or ``max_iter`` is reached). Use it with a tangent that is
        not the exact derivative, such as the secant stiffness of
        ``CohesiveInterface.create_damage_fns(..., tangent="secant")``: such an
        iteration converges but its residual norm need not fall at every
        step, so the backtracking would stop it early. Honored by the solvers
        built with ``extra_residual_fn`` (assembled and matrix-free paths).
    verbose : bool, default False
        Print the residual norm at each Newton iteration. Emitted with
        ``jax.debug.print`` so it works inside the traced ``lax.while_loop``
        (and under ``jax.jit`` / ``jax.vmap``). This is independent of the
        *linear* solver's ``verbose`` (``DirectSolverOptions`` /
        ``KrylovSolverOptions``), which controls linear-solve diagnostics.
    """

    tol: float = 1e-6
    rel_tol: float = 1e-8
    max_iter: int = 100
    line_search_max_backtracks: int = 30
    line_search_c1: float = 1e-4
    line_search_rho: float = 0.5
    raise_on_line_search_failure: bool = True
    line_search: bool = True
    verbose: bool = False


@dataclass(frozen=True)
class SolverOptions(AbstractSolverOptions):
    """Deprecated legacy solver options.

    This class is intentionally disabled.  It previously mixed linear solver
    configuration and Newton controls in one object, which made solver-path
    behavior difficult to reason about and maintain.

    Use the new option classes instead:

    - ``DirectSolverOptions`` for direct linear solvers
    - ``KrylovSolverOptions`` for iterative linear solvers

    Newton/mode-specific options are being migrated separately.

    Parameters
    ----------
    tol : float, default 1e-6
        Absolute tolerance for residual vector (l2 norm)
    rel_tol : float, default 1e-8
        Relative tolerance for residual vector (l2 norm)
    max_iter : int, default 100
        Maximum number of Newton iterations
    linear_solver : str, optional
        Linear solver type. If not specified, automatically selects based on backend:
        - GPU backend: "cudss" (cuDSS direct solver, requires CUDA)
        - CPU backend: "cg" (Conjugate Gradient, JAX-native)
        Manual options: "cg", "bicgstab", "gmres", "spsolve", "cudss"
    linear_solver_tol : float, default 1e-10
        Tolerance for linear solver
    linear_solver_atol : float, default 1e-10
        Absolute tolerance for linear solver
    linear_solver_maxiter : int, default 10000
        Maximum iterations for linear solver
    linear_solver_x0_fn : callable, optional
        Custom function to compute initial guess: f(current_sol) -> x0
    cudss_options : CUDSSOptions, optional
        CuDSS-specific options (mtype_id, mview_id, device_id)
    line_search_max_backtracks : int, default 30
        Maximum number of backtracking steps in Armijo line search
    line_search_c1 : float, default 1e-4
        Armijo constant for sufficient decrease condition
    line_search_rho : float, default 0.5
        Backtracking factor for line search (alpha *= rho each iteration)
    """

    tol: float = 1e-6
    rel_tol: float = 1e-8
    max_iter: int = 100
    linear_solver: Optional[str] = None  # Auto-detected based on backend if not specified
    linear_solver_tol: float = 1e-10
    linear_solver_atol: float = 1e-10
    linear_solver_maxiter: int = 10000
    linear_solver_x0_fn: Optional[Callable] = None  # Function to compute initial guess: f(current_sol) -> x0
    cudss_options: CUDSSOptions = None  # Will be set to default in __post_init__
    line_search_max_backtracks: int = 30
    line_search_c1: float = 1e-4
    line_search_rho: float = 0.5

    def __post_init__(self):
        raise RuntimeError(
            "SolverOptions has been removed. "
            "Migrate to DirectSolverOptions or KrylovSolverOptions."
        )


# ============================================================================
# Direct Solver Options
# ============================================================================

@dataclass(frozen=True)
class DirectSolverOptions(AbstractSolverOptions):
    """Configuration for direct linear solvers.

    Parameters
    ----------
    solver : str, default "auto"
        Direct solver algorithm:
        - "auto": Automatically selected based on backend and matrix property
          (CUDA -> cudss, CPU SPD -> cholmod, otherwise umfpack).
          Resolved at create_solver time.
        - "cudss": NVIDIA cuDSS direct solver (GPU only)
        - "spsolve": sparse direct solve via SciPy callback (CPU host)
        - "umfpack": sparse direct solve via scikit-sparse UMFPACK (CPU host)
        - "cholmod": CHOLMOD sparse Cholesky via scikit-sparse (SPD)
    cudss_options : CUDSSOptions, optional
        cuDSS-specific configuration. Only used when solver="cudss".
        Auto-configured when solver="auto" and backend is CUDA.
    sksparse_options : SKSPARSEOptions, optional
        Host-side direct solver configuration shared by ``spsolve``,
        ``umfpack``, and ``cholmod``.
    prewarm : bool, default True
        Whether ``create_solver`` factorizes a sample Jacobian before
        returning, so the direct backend's first-call initialization happens
        outside any JAX trace.

        Leave it on wherever the solver is called from inside ``jit``, ``vmap``
        or a gradient: that initialization captures closure state, and
        capturing it from a traced call leaves tracers in it. Optimization and
        Newton paths are in that position.

        Turn it off for a PURE SOLVE -- one eager forward solve, no
        differentiation -- where the first real call is untraced and can do
        the initialization itself. The prewarm is not free: it assembles a
        Jacobian and factorizes it, which the solve then does again.
        Measured on a 746-cell elasticity problem with a cold compilation
        cache, ``create_solver`` was 80.6 s with it.
    """
    solver: str = "auto"
    cudss_options: CUDSSOptions = None
    sksparse_options: SKSPARSEOptions = None
    reuse_factorization: bool = False
    prewarm: bool = True

    def __post_init__(self):
        valid_solvers = ("auto", "cudss", "spsolve", "umfpack", "cholmod")
        if self.solver not in valid_solvers:
            raise ValueError(
                f"Invalid direct solver: {self.solver}. "
                f"Choose from {valid_solvers}"
            )
        if self.cudss_options is None:
            object.__setattr__(self, 'cudss_options', CUDSSOptions())
        if self.sksparse_options is None:
            object.__setattr__(self, 'sksparse_options', SKSPARSEOptions())

    def uses_x0(self) -> bool:
        """Direct solvers do not consume an initial iterate."""
        return False

def resolve_direct_solver(
    options: DirectSolverOptions,
    matrix_property: MatrixProperty,
    matrix_view: MatrixView,
) -> DirectSolverOptions:
    """Resolve "auto" to a concrete direct solver based on backend and matrix property.

    The selection follows a priority order inspired by COMSOL's solver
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
    options : DirectSolverOptions
        Options with solver possibly set to "auto".
    matrix_property : MatrixProperty
        Detected matrix property (SPD, SYMMETRIC, GENERAL).
    matrix_view : MatrixView
        Problem's matrix storage format. Used to fill backend defaults when
        corresponding option fields are not explicitly set.

    Returns
    -------
    DirectSolverOptions
        Options with solver resolved to a concrete algorithm.
    """
    if options.solver != "auto":
        detect_available_solver_backends(options.solver)
        # `replace`, not a field-by-field rebuild. These three resolutions
        # used to enumerate every field, so each one silently dropped any
        # field added later -- `prewarm` arrived and `resolve_direct_solver`
        # reset it to the default on its way through, which looked exactly
        # like the flag not working.
        return replace(options, solver=options.solver)

    available_solvers = set(detect_available_solver_backends("auto"))
    has_spsolve_backend = "spsolve" in available_solvers
    has_cudss_backend = "cudss" in available_solvers
    has_cholmod = "cholmod" in available_solvers
    has_umfpack = "umfpack" in available_solvers

    sksparse_opts = options.sksparse_options

    if has_cudss_backend:
        mp_to_cudss = {
            MatrixProperty.SPD: CUDSSMatrixType.SPD,
            MatrixProperty.SYMMETRIC: CUDSSMatrixType.SYMMETRIC,
            MatrixProperty.GENERAL: CUDSSMatrixType.GENERAL,
        }
        cudss_mtype = mp_to_cudss[matrix_property]
        mv_to_cudss = {
            MatrixView.UPPER: CUDSSMatrixView.UPPER,
            MatrixView.LOWER: CUDSSMatrixView.LOWER,
        }
        cudss_mview = mv_to_cudss.get(matrix_view, options.cudss_options.matrix_view)

        # replace(): every other field (device, devices, factor precision, ...)
        # carries over from the caller's options
        cudss_opts = replace(options.cudss_options, matrix_type=cudss_mtype,
                             matrix_view=cudss_mview)
        resolved = replace(
            options,
            solver="cudss",
            cudss_options=cudss_opts,
            sksparse_options=sksparse_opts,
        )
        logger.info(
            f"DirectSolver auto: matrix_property={matrix_property.name} "
            f"-> cudss (matrix_type={cudss_mtype.name})"
        )
        return resolved
    if matrix_property == MatrixProperty.SPD:
        if has_cholmod:
            solver = "cholmod"
        elif has_umfpack:
            solver = "umfpack"
        elif has_spsolve_backend:
            solver = "spsolve"
        else:
            raise RuntimeError(
                "No direct solver backend is available for solver='auto'. "
                f"Available solvers: {tuple(sorted(available_solvers))}"
            )
    else:
        if has_umfpack:
            solver = "umfpack"
        elif has_spsolve_backend:
            solver = "spsolve"
        else:
            raise RuntimeError(
                "No direct solver backend is available for solver='auto'. "
                f"Available solvers: {tuple(sorted(available_solvers))}"
            )

    sksparse_lower = options.sksparse_options.lower
    if matrix_property == MatrixProperty.SPD:
        if matrix_view == MatrixView.UPPER:
            sksparse_lower = False
        elif matrix_view in (MatrixView.LOWER, MatrixView.FULL):
            sksparse_lower = True

    sksparse_opts = SKSPARSEOptions(
        vmap_method=options.sksparse_options.vmap_method,
        order=options.sksparse_options.order,
        lower=sksparse_lower,
    )

    resolved = replace(options, solver=solver, sksparse_options=sksparse_opts)
    logger.info(
        f"DirectSolver auto: matrix_property={matrix_property.name} -> {solver}"
    )
    return resolved


# ============================================================================
# Iterative Solver Options
# ============================================================================

@dataclass(frozen=True)
class KrylovSolverOptions(AbstractSolverOptions):
    """Configuration for iterative linear solvers (cg, bicgstab, gmres).

    Parameters
    ----------
    solver : str, default "auto"
        Iterative solver algorithm:
        - "auto": Automatically selected based on matrix property.
          SPD -> cg, SYMMETRIC -> bicgstab, GENERAL -> gmres.
          Resolved at create_solver time.
        - "cg": Conjugate Gradient (for SPD matrices)
        - "bicgstab": BiCGSTAB (for symmetric/general matrices)
        - "gmres": GMRES (for general matrices)
    tol : float, default 1e-10
        Relative tolerance for the iterative solver.
    atol : float, default 1e-10
        Absolute tolerance for the iterative solver.
    maxiter : int, default 10000
        Maximum number of iterations.
    restart : int, optional
        Restart parameter for GMRES. Only used when solver='gmres'.
        If None, 20 (the hybrid Newton-Krylov path of ``extra_residual_fn`` uses min(200, n), n the system size).
    x0_fn : callable, optional
        Custom function to compute initial guess: f(current_sol) -> x0.
    operator : str, default "auto"
        How the Krylov method multiplies by the operator:
        - "matfree": the matrix-free matvec (a residual JVP); nothing assembled.
        - "assembled": the assembled CSR values, laid out as ELL for patterns
          with near-uniform rows (one gather and a row sum per product). The
          fastest product, at the cost of one assembly and the matrix in memory.
        - "auto": "assembled" when the values exist anyway (a preconditioner
          such as :func:`feax.jacobi` assembled them), else "matfree".

    Notes
    -----
    The preconditioner is not an option: pass it to :func:`feax.create_solver`
    as ``preconditioner=`` (e.g. :func:`feax.jacobi`, :func:`feax.amg`, or any
    ``preconditioner(op) -> M`` callable); see :mod:`feax.solvers.preconditioners`.
    """
    solver: str = "auto"
    tol: float = 1e-10
    atol: float = 1e-10
    maxiter: int = 10000
    restart: Optional[int] = None
    x0_fn: Optional[Callable] = None
    operator: str = "auto"

    def __post_init__(self):
        if self.operator not in ("auto", "matfree", "assembled"):
            raise ValueError(
                f"Invalid operator: {self.operator}. Choose from ('auto', 'matfree', 'assembled')")
        valid_solvers = ("auto", "cg", "bicgstab", "gmres")
        if self.solver not in valid_solvers:
            raise ValueError(
                f"Invalid iterative solver: {self.solver}. "
                f"Choose from {valid_solvers}"
            )

    def uses_x0(self) -> bool:
        """Iterative solvers consume an initial iterate."""
        return True

def resolve_iterative_solver(
    options: KrylovSolverOptions,
    matrix_property: MatrixProperty,
) -> KrylovSolverOptions:
    """Resolve "auto" to a concrete iterative solver based on matrix property.

    Selection mapping::

        SPD       →  cg        (Conjugate Gradient — optimal for SPD)
        SYMMETRIC →  bicgstab  (no symmetry exploitation, but robust)
        GENERAL   →  gmres     (general-purpose Krylov method)

    Parameters
    ----------
    options : KrylovSolverOptions
        Options with solver possibly set to "auto".
    matrix_property : MatrixProperty
        Detected matrix property (SPD, SYMMETRIC, GENERAL).

    Returns
    -------
    KrylovSolverOptions
        Options with solver resolved to a concrete algorithm.
        If solver != "auto", returns the input unchanged.
    """
    if options.solver != "auto":
        return options

    mp_to_solver = {
        MatrixProperty.SPD: "cg",
        MatrixProperty.SYMMETRIC: "bicgstab",
        MatrixProperty.GENERAL: "gmres",
    }
    solver_name = mp_to_solver[matrix_property]

    resolved = KrylovSolverOptions(
        solver=solver_name,
        tol=options.tol,
        atol=options.atol,
        maxiter=options.maxiter,
        restart=options.restart,
        x0_fn=options.x0_fn,
        operator=options.operator,
        check_convergence=options.check_convergence,
        convergence_threshold=options.convergence_threshold,
        verbose=options.verbose,
    )
    logger.info(
        f"IterativeSolver auto: matrix_property={matrix_property.name} "
        f"-> {solver_name}"
    )
    return resolved


# ============================================================================
# Algebraic Multigrid (AMG): moved to feax.solvers.preconditioners
# ============================================================================

class AMGSolverOptions:
    """Removed. AMG is a preconditioner, not a solver option.

    Build it with :func:`feax.amg` (configured by :class:`feax.AMGOptions`) and
    pass it to :func:`feax.create_solver` together with the outer Krylov
    settings::

        P = fe.amg(problem, bc, tp, fe.AMGOptions(near_nullspace="rigid_body"))
        solver = fe.create_solver(problem, bc, fe.KrylovSolverOptions(solver="cg", tol=1e-8),
                                  preconditioner=P, ...)
    """

    def __init__(self, *args, **kwargs):
        raise TypeError(
            "AMGSolverOptions was removed: AMG is now a preconditioner. Use "
            "fe.create_solver(..., KrylovSolverOptions(solver=..., tol=..., maxiter=...), "
            "preconditioner=fe.amg(problem, bc, tp, fe.AMGOptions(...)))."
        )
