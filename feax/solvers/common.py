"""Shared solver helpers.

Small stateless utilities used across linear/newton/reduced solver modules.
"""

import jax
import jax.numpy as np

from ..problem import MatrixView
from .options import DirectSolverOptions, KrylovSolverOptions, SolverOptions


def _safe_negate(x):
    """Negate array, handling JAX's float0 type for zero gradients."""
    if hasattr(x, 'dtype'):
        dtype_str = str(x.dtype)
        if 'float0' in dtype_str or 'V' in dtype_str:
            return x
    return -x


def create_x0(bc_rows=None, bc_vals=None, P_mat=None):
    """Create BC-aware initial guess function for linear increments."""

    def x0_fn(current_sol):
        if bc_rows is None or bc_vals is None:
            return np.zeros_like(current_sol)

        bc_rows_array = np.array(bc_rows) if isinstance(bc_rows, (tuple, list)) else bc_rows
        bc_vals_array = np.array(bc_vals) if isinstance(bc_vals, (tuple, list)) else bc_vals

        if P_mat is not None:
            x0_1 = np.zeros(P_mat.shape[0])
            x0_1 = x0_1.at[bc_rows_array].set(bc_vals_array)

            current_sol_full = P_mat @ current_sol
            x0_2 = np.zeros(P_mat.shape[0])
            x0_2 = x0_2.at[bc_rows_array].set(current_sol_full[bc_rows_array])

            x0 = P_mat.T @ (x0_1 - x0_2)
        else:
            x0_1 = np.zeros_like(current_sol)
            x0_1 = x0_1.at[bc_rows_array].set(bc_vals_array)

            x0_2 = np.zeros_like(current_sol)
            x0_2 = x0_2.at[bc_rows_array].set(current_sol[bc_rows_array])

            x0 = x0_1 - x0_2

        return x0

    return x0_fn


def create_x0_parametric(P_mat=None):
    """Create BC-aware initial guess function that takes bc as an explicit argument.

    Unlike :func:`create_x0` which captures ``bc_rows``/``bc_vals`` in a closure,
    this version accepts a :class:`DirichletBC` so it can be traced under ``jax.vmap``.
    """

    def x0_fn(current_sol, bc):
        bc_rows_array = bc.bc_rows
        bc_vals_array = bc.bc_vals

        if P_mat is not None:
            x0_1 = np.zeros(P_mat.shape[0])
            x0_1 = x0_1.at[bc_rows_array].set(bc_vals_array)
            current_sol_full = P_mat @ current_sol
            x0_2 = np.zeros(P_mat.shape[0])
            x0_2 = x0_2.at[bc_rows_array].set(current_sol_full[bc_rows_array])
            x0 = P_mat.T @ (x0_1 - x0_2)
        else:
            x0_1 = np.zeros_like(current_sol)
            x0_1 = x0_1.at[bc_rows_array].set(bc_vals_array)
            x0_2 = np.zeros_like(current_sol)
            x0_2 = x0_2.at[bc_rows_array].set(current_sol[bc_rows_array])
            x0 = x0_1 - x0_2

        return x0

    return x0_fn


def _as_csr_triple(A):
    """Return ``(csr_data, csr_indptr, csr_indices)`` for a direct backend.

    Direct backends consume the deduplicated CSR produced by the CSR-direct
    assembly path (:class:`feax.csr.CSRMatrix`, from
    :func:`create_J_bc_csr_function` / :func:`create_J_bc_csr_parametric`), so no
    conversion is needed.
    """
    from ..csr import CSRMatrix
    from .preconditioners import LinearOperator
    if isinstance(A, LinearOperator):
        A = A.csr
    if not isinstance(A, CSRMatrix):
        raise TypeError(
            "Direct solvers require a feax.csr.CSRMatrix (the CSR-direct "
            f"assembly output), got {type(A).__name__}. Assemble the Jacobian "
            "with create_J_bc_csr_function / create_J_bc_csr_parametric."
        )
    return A.data, A.indptr, A.indices


def create_direct_solve_fn(
    options: DirectSolverOptions,
    *,
    cache_namespace: str = "global",
):
    """Create a direct linear solve function."""
    if options.solver == "auto":
        raise ValueError(
            "DirectSolverOptions.solver is 'auto' (unresolved). "
            "Call resolve_direct_solver() before create_direct_solve_fn()."
        )
    solver = options.solver

    if solver == "spsolve":
        from .direct.spsolve import spsolve
        def solve(A, b, x0=None, preconditioner=None):
            csr_data, csr_offsets, csr_columns = _as_csr_triple(A)
            x = spsolve(
                b_values=b,
                csr_values=csr_data,
                csr_offsets=csr_offsets,
                csr_columns=csr_columns,
                reorder=1,
                vmap_method=options.sksparse_options.vmap_method,
            )
            return x
        return solve

    if solver == "umfpack":
        from .direct.umfpack import umfpack_solve
        def solve(A, b, x0=None, preconditioner=None):
            csr_data, csr_offsets, csr_columns = _as_csr_triple(A)
            x = umfpack_solve(
                b_values=b,
                csr_values=csr_data,
                csr_offsets=csr_offsets,
                csr_columns=csr_columns,
                trans="N",
                cache_namespace=cache_namespace,
                vmap_method=options.sksparse_options.vmap_method,
            )
            return x
        return solve

    if solver == "cholmod":
        from .direct.cholmod import cholmod_solve
        def solve(A, b, x0=None, preconditioner=None):
            csr_data, csr_offsets, csr_columns = _as_csr_triple(A)
            x = cholmod_solve(
                b_values=b,
                csr_values=csr_data,
                csr_offsets=csr_offsets,
                csr_columns=csr_columns,
                lower=options.sksparse_options.lower,
                order=options.sksparse_options.order,
                cache_namespace=cache_namespace,
                vmap_method=options.sksparse_options.vmap_method,
            )
            return x
        return solve

    if solver == "cudss":
        from feax.solvers._cudss_compat import CuDSSSolver
        cudss_solver = None
        _actual_nnz = None

        def solve(A, b, x0=None, preconditioner=None):
            nonlocal cudss_solver, _actual_nnz
            csr_data, csr_offsets, csr_columns = _as_csr_triple(A)

            if cudss_solver is None:
                csr_offsets = csr_offsets.astype(np.int32)
                # BCSR from padded BCOO may contain trailing entries with
                # out-of-bounds column indices beyond offsets[-1].  Trim to
                # the actual nnz so cuDSS never sees invalid columns.
                _actual_nnz = int(csr_offsets[-1])
                csr_columns = csr_columns[:_actual_nnz].astype(np.int32)
                import warnings
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    cudss_solver = CuDSSSolver(
                        csr_offsets=csr_offsets,
                        csr_columns=csr_columns,
                        device_id=options.cudss_options.device_id,
                        mtype_id=options.cudss_options.mtype_id,
                        mview_id=options.cudss_options.mview_id,
                        devices=getattr(options.cudss_options, "devices", None),
                        **_cudss_factor_kwargs(options.cudss_options),
                    )
            csr_values = csr_data[:_actual_nnz]
            x, _ = cudss_solver(b, csr_values)
            return x
        return solve

    raise ValueError(
        f"Unknown direct solver: {solver}. "
        "Choose from ('cudss', 'spsolve', 'umfpack', 'cholmod')"
    )


def create_direct_factorizer(options: DirectSolverOptions):
    """Host-side factorization that is kept and reused across calls.

    ``factor(A)`` factorizes the ``CSRMatrix`` ``A`` and returns
    ``solve(b)``, which reuses that factorization for any number of
    right-hand sides. Call it eagerly (outside ``jit``): it holds state.

    With cuDSS the symbolic analysis is done on the first call only; later
    calls re-factorize the same cuDSS entry with the new values
    (``refactorize``: same reordering, same device memory), so a sequence of
    linearizations holds one factorization, not one per call. The sparsity
    pattern must stay that of the first call; a call with a different
    pattern size releases the entry and analyzes afresh. The other backends
    have no reusable handle: ``solve(b)`` solves with ``A`` each time.
    """
    if options.solver == "auto":
        raise ValueError(
            "DirectSolverOptions.solver is 'auto' (unresolved). "
            "Call resolve_direct_solver() before create_direct_factorizer().")
    if options.solver != "cudss":
        fn = create_direct_solve_fn(options)
        return lambda A: (lambda b: fn(A, b, None))

    from feax.solvers._cudss_compat import solve_with
    co = options.cudss_options
    state = {"token": None, "key": None}

    def factor(A):
        token = _cudss_factor_token(A, state, co)
        return lambda b: solve_with(token, b)

    return factor


def _cudss_factor_kwargs(co):
    """Precision keywords of ``factorize`` from a ``CUDSSOptions`` (older option
    objects without them: fp64)."""
    fk = getattr(co, "factor_kwargs", None)
    return dict(fk) if fk is not None else {}


def _cudss_factor_token(A, state, co):
    """Factorize ``A`` with cuDSS, re-factorizing the entry held in ``state``
    when the pattern size is unchanged; returns the (pytree) factor token."""
    from feax.solvers._cudss_compat import factorize, refactorize, release
    data, indptr, indices = _as_csr_triple(A)
    nnz = int(indptr[-1])        # padded BCOO -> BCSR may carry trailing entries
    values = data[:nnz]
    key = (int(indptr.shape[0]), nnz)
    token = state["token"]
    if token is not None and key != state["key"]:
        release(token)
        token = None
    if token is None:
        token = factorize(values, indptr.astype(np.int32), indices[:nnz].astype(np.int32),
                          device_id=co.device_id, mtype_id=co.mtype_id, mview_id=co.mview_id,
                          devices=getattr(co, "devices", None), **_cudss_factor_kwargs(co))
    else:
        token = refactorize(token, values)
    state["token"], state["key"] = token, key
    return token


def _token_solve(token, b):
    from feax.solvers._cudss_compat import solve_with
    return solve_with(token, b)


def _token_precondition(token, b):
    """``M b`` of a factor token used as a preconditioner: a float32 factor
    (:class:`MixedToken`) is applied once, without fp64 refinement — the Krylov
    solve around it corrects the rounding."""
    from feax.solvers._cudss_compat import MixedToken, solve_with
    if isinstance(token, MixedToken):
        return solve_with(token.inner, b.astype(np.float32)).astype(b.dtype)
    return solve_with(token, b)


def _matrix_solve(fn, A, b):
    return fn(A, b, None)


def create_direct_preconditioner(options: DirectSolverOptions):
    """``factor(A) -> M``: a direct factorization of ``A`` as a preconditioner
    that can be called inside ``jax.jit``.

    ``M(b) ≈ A⁻¹ b`` is a pytree (a :class:`jax.tree_util.Partial` over the
    cuDSS factor token, or over ``A`` for the host backends), so it can be an
    *argument* of a jitted Krylov solve: GMRES on an exact operator,
    preconditioned by the factorization of a nearby matrix (an element-wise
    tangent, the tangent of an earlier iterate), runs as one compiled loop,
    and a new factorization does not recompile it. ``factor`` itself runs
    eagerly; as in :func:`create_direct_factorizer`, cuDSS keeps one entry
    and re-factorizes it while the pattern size is unchanged. With
    ``CUDSSOptions(factor_precision="float32")`` the factorization is fp32 and
    ``M`` applies it once, without the fp64 refinement of the direct solve.

    Examples
    --------
    >>> factor = create_direct_preconditioner(resolve_direct_solver(
    ...     DirectSolverOptions(), MatrixProperty.SYMMETRIC, MatrixView.FULL))
    >>> @jax.jit
    ... def solve(K, M, b):
    ...     return jax.scipy.sparse.linalg.gmres(lambda v: K @ v, b, M=M)[0]
    >>> x = solve(K, factor(K_element), b)
    """
    if options.solver == "auto":
        raise ValueError(
            "DirectSolverOptions.solver is 'auto' (unresolved). "
            "Call resolve_direct_solver() before create_direct_preconditioner().")
    if options.solver != "cudss":
        import functools
        apply = functools.partial(_matrix_solve, create_direct_solve_fn(options))
        return lambda A: jax.tree_util.Partial(apply, A)     # one apply: one jit cache key
    state = {"token": None, "key": None}
    co = options.cudss_options
    return lambda A: jax.tree_util.Partial(_token_precondition,
                                           _cudss_factor_token(A, state, co))


def create_iterative_solve_fn(options: KrylovSolverOptions, preconditioner=None):
    """Create an iterative linear solve function ``solve(A, b, x0, preconditioner=None)``.

    ``A`` may be an assembled ``CSRMatrix``, a matvec callable, or a
    :class:`feax.solvers.preconditioners.LinearOperator`. The preconditioner
    (the one bound here, or the per-call override) is called with the
    operator of the solve, ``preconditioner(op) -> M``, so it is rebuilt from
    the current operator every time.
    """
    if options.solver == "auto":
        raise ValueError(
            "KrylovSolverOptions.solver is 'auto' (unresolved). "
            "Call resolve_iterative_solver() before create_iterative_solve_fn()."
        )
    from .preconditioners import LinearOperator

    def operator_and_M(A, override):
        op = LinearOperator.wrap(A)
        P = preconditioner if override is None else override
        M = None if P is None else P(op)
        # "auto": multiply with the assembled values when they exist anyway (the
        # preconditioner assembled them, or A came assembled), else matrix-free.
        mode = options.operator
        if mode == "assembled" or (mode == "auto" and op.has_csr):
            mv = op.assembled_matvec()
            if mv is not None:
                return mv, M
        return op.matvec, M

    if options.solver == "cg":
        def solve(A, b, x0, preconditioner=None):
            A, M = operator_and_M(A, preconditioner)
            x, _ = jax.scipy.sparse.linalg.cg(
                A, b, x0=x0, M=M,
                tol=options.tol,
                atol=options.atol,
                maxiter=options.maxiter
            )
            return x
        return solve

    if options.solver == "bicgstab":
        def solve(A, b, x0, preconditioner=None):
            A, M = operator_and_M(A, preconditioner)
            x, _ = jax.scipy.sparse.linalg.bicgstab(
                A, b, x0=x0, M=M,
                tol=options.tol,
                atol=options.atol,
                maxiter=options.maxiter
            )
            return x
        return solve

    if options.solver == "gmres":
        _restart = getattr(options, 'restart', None) or 20
        def solve(A, b, x0, preconditioner=None):
            A, M = operator_and_M(A, preconditioner)
            x, _ = jax.scipy.sparse.linalg.gmres(
                A, b, x0=x0, M=M,
                tol=options.tol,
                atol=options.atol,
                maxiter=options.maxiter,
                restart=_restart,
            )
            return x
        return solve

    raise ValueError(
        f"Unknown iterative solver: {options.solver}. "
        "Choose from ('cg', 'bicgstab', 'gmres')"
    )


def create_linear_solve_fn(
    solver_options,
    *,
    preconditioner=None,
    cache_namespace: str = "global",
):
    """Create a linear solve function ``solve(A, b, x0, preconditioner=None)``.

    ``preconditioner`` (``preconditioner(op) -> M``) is bound as the default of
    a Krylov solve; direct solves have none (passing one is an error).
    """
    if isinstance(solver_options, SolverOptions):
        raise RuntimeError(
            "SolverOptions has been removed. "
            "Use DirectSolverOptions or KrylovSolverOptions."
        )

    if isinstance(solver_options, DirectSolverOptions):
        if preconditioner is not None:
            raise ValueError(
                "A preconditioner has no effect with a direct solver "
                f"({solver_options.solver}); use KrylovSolverOptions with it, or drop it.")
        return create_direct_solve_fn(
            solver_options,
            cache_namespace=cache_namespace,
        )
    if isinstance(solver_options, KrylovSolverOptions):
        return create_iterative_solve_fn(solver_options, preconditioner=preconditioner)
    raise TypeError(
        "Unsupported solver option type. "
        f"Expected DirectSolverOptions or KrylovSolverOptions, got {type(solver_options).__name__}."
    )


def prewarm_direct_solvers(
    problem,
    bc,
    traced_params,
    J_bc_func,
    forward_options,
    adjoint_options,
    forward_solve_fn,
    adjoint_solve_fn,
    traced_structure=None,
    J_bc_func_parametric=None,
):
    """Pre-warm direct solve closures with concrete CSR structure.

    This must run outside JAX tracing so the first-call direct initialization
    does not capture tracers in closure state.

    When ``traced_structure`` is given, the sample Jacobian is assembled on the
    TracedStructure path (``J_bc_func_parametric``) so it never touches the
    no-TracedStructure host slot maps — which may already have been released by
    ``TracedStructure.from_problem(free_scratch=True)``. Falls back to the
    closure ``J_bc_func`` (no-TracedStructure path) otherwise.
    """

    def _is_direct_solver(opts):
        return isinstance(opts, DirectSolverOptions)

    def _wants_prewarm(opts):
        # `prewarm=False` is a pure solve saying it will do the
        # initialization itself on its own untraced first call.
        return _is_direct_solver(opts) and getattr(opts, "prewarm", True)

    if traced_params is None:
        return

    if not (_wants_prewarm(forward_options) or _wants_prewarm(adjoint_options)):
        return

    from ..utils import zero_like_initial_guess

    initial_tmp = zero_like_initial_guess(problem, bc)
    if traced_structure is not None and J_bc_func_parametric is not None:
        sample_J = J_bc_func_parametric(initial_tmp, traced_params, bc, traced_structure)
    else:
        sample_J = J_bc_func(initial_tmp, traced_params)
    b_tmp = np.zeros(sample_J.shape[0])

    if _wants_prewarm(forward_options):
        print("[feax] Pre-warming direct solver (forward) with sample Jacobian...")
        forward_solve_fn(sample_J, b_tmp, b_tmp)
        print("[feax] direct solver (forward) initialized.")
    if _wants_prewarm(adjoint_options) and adjoint_solve_fn is not forward_solve_fn:
        print("[feax] Pre-warming direct solver (adjoint) with sample Jacobian...")
        adjoint_solve_fn(sample_J, b_tmp, b_tmp)
        print("[feax] direct solver (adjoint) initialized.")


def _extract_sparse_diagonal(A):
    """Extract sparse matrix diagonal as dense vector."""
    from ..csr import CSRMatrix
    if isinstance(A, CSRMatrix):
        return A.diagonal()
    n = A.shape[0]
    diagonal_mask = A.indices[:, 0] == A.indices[:, 1]
    diagonal_indices = np.where(diagonal_mask, A.indices[:, 0], n)
    diagonal_values = np.where(diagonal_mask, A.data, 0.0)
    diag = np.zeros(n, dtype=A.data.dtype)
    return diag.at[diagonal_indices].add(diagonal_values)


def _matvec_with_matrix_view(A, x, matrix_view: MatrixView):
    """Apply matrix-vector product respecting stored matrix view."""
    from .preconditioners import LinearOperator
    if isinstance(A, LinearOperator):
        A = A.csr if A.has_csr else A.matvec
    if callable(A):
        return A(x)

    if matrix_view in (MatrixView.UPPER, MatrixView.LOWER):
        diag = _extract_sparse_diagonal(A)
        return A @ x + A.transpose() @ x - diag * x

    return A @ x


def check_convergence(A, x, b, solver_options, matrix_view: MatrixView, solver_label: str):
    """Check relative residual and return NaN solution when convergence fails."""
    residual = _matvec_with_matrix_view(A, x, matrix_view) - b
    residual_norm = np.linalg.norm(residual)
    b_norm = np.linalg.norm(b)
    rel_residual = residual_norm / (b_norm + 1e-12)

    if getattr(solver_options, "verbose", False):
        jax.debug.print(
            "{label} residual: abs={r:.6e}, rel={rr:.6e}",
            label=solver_label,
            r=residual_norm,
            rr=rel_residual,
        )

    return np.where(
        rel_residual < getattr(solver_options, "convergence_threshold", 0.1),
        x,
        np.full_like(x, np.nan),
    )
