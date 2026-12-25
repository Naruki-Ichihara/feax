"""Reduced solver path for periodic constraints.

This module contains the P-matrix reduced solve path used by
``feax.solver.create_solver`` when ``P is not None``.

Two operator representations:

* **matrix-free** (``KrylovSolverOptions``): the reduced operator ``PᵀJP`` is
  applied as three matvecs ``Pᵀ(J(P v))`` — never assembled.
* **assembled** (``DirectSolverOptions`` / an AMG preconditioner that rebuilds): the reduced
  pattern is computed by a boolean triple product of the known ``P`` and
  connectivity patterns (:func:`feax.asd.reduced_operator_pattern`), and the
  operator is materialized from its matrix-free action by colored probing
  (:func:`feax.asd.operator_assembler`) — enabling direct factorization and
  AMG preconditioning for periodic problems.
"""

import dataclasses

import numpy as onp

import jax
import jax.numpy as np

from ..assembler import (
    create_matfree_res_J_parametric,
    create_res_bc_parametric,
)
from ..DCboundary import DirichletBC
from .common import (
    _safe_negate,
    create_iterative_solve_fn,
    create_linear_solve_fn,
)
from .options import (
    DirectSolverOptions,
    KrylovSolverOptions,
    MatrixProperty,
    resolve_direct_solver,
    resolve_iterative_solver,
)


def _validate_bc_pairing(P, bc):
    """Reject Dirichlet rows that land on part of a periodic equivalence class.

    Symmetric elimination replaces a Dirichlet row/column by identity in the
    FULL system; the reduction ``Pᵀ(·)P`` then sums that identity row with the
    physical rows of the dof's periodic partners, so the constraint is
    silently diluted instead of enforced. A pin is exact only when the dof is
    unpaired (its reduced column has a single member — e.g. an interior node)
    or when its WHOLE class is pinned (every partner row is an identity row
    too, as with a Dirichlet face crossing a periodic pairing).
    """
    bc_rows = onp.asarray(bc.bc_rows).ravel()
    if bc_rows.size == 0:
        return
    idx = onp.asarray(P.indices)
    rows, cols = idx[:, 0], idx[:, 1]
    col_of = onp.full(P.shape[0], -1, onp.int64)
    col_of[rows] = cols
    class_size = onp.bincount(cols, minlength=P.shape[1])
    bc_mask = onp.zeros(P.shape[0], bool)
    bc_mask[bc_rows] = True
    bc_per_class = onp.bincount(cols[bc_mask[rows]], minlength=P.shape[1])

    c = col_of[bc_rows]
    bad = bc_rows[(c >= 0) & (class_size[c] > 1) & (bc_per_class[c] < class_size[c])]
    if bad.size:
        raise ValueError(
            f"Dirichlet BC on periodically paired dof(s) {bad[:10].tolist()}"
            f"{'...' if bad.size > 10 else ''}: the PᵀJP reduction folds the "
            "eliminated row together with its periodic partners, so the "
            "constraint is NOT enforced. Pin an unpaired dof (e.g. an "
            "interior node) or constrain the entire periodic class (all "
            "paired faces/edges/corners of that dof).")


def _project_reduced_nullspace(P, B_full):
    """Project a full-space near-null-space onto the reduced space.

    ``B_red = diag(1/colsum(P)) PᵀB`` — the (weighted) pseudo-inverse pullback,
    exact for the 0/1 master-slave prolongations produced by
    ``feax.flat.pbc.prolongation_matrix``.
    """
    import scipy.sparse as sp
    idx = onp.asarray(P.indices)
    P_sp = sp.coo_matrix((onp.asarray(P.data), (idx[:, 0], idx[:, 1])),
                         shape=P.shape).tocsr()
    w = onp.asarray(P_sp.T @ onp.ones(P.shape[0]))
    return (P_sp.T @ onp.asarray(B_full)) / onp.maximum(w, 1e-30)[:, None]


def _reduced_amg_options(options, problem, bc, P, n_red):
    """AMG options with the near-null-space mapped into the reduced space."""
    from .amg import rigid_body_modes
    ns = options.near_nullspace
    if ns is None or (isinstance(ns, str) and ns.lower() == "rigid_body"):
        B = rigid_body_modes(problem, bc)
        ns_red = _project_reduced_nullspace(P, B) if B is not None else "constant"
    elif isinstance(ns, str):
        ns_red = ns                              # "constant" / "adaptive_sa"
    else:
        ns = onp.asarray(ns)
        if ns.shape[0] == P.shape[0]:
            ns_red = _project_reduced_nullspace(P, ns)
        elif ns.shape[0] == n_red:
            ns_red = ns
        else:
            raise ValueError(
                f"near_nullspace has {ns.shape[0]} rows; expected the full "
                f"({P.shape[0]}) or reduced ({n_red}) DOF count.")
    return dataclasses.replace(options, near_nullspace=ns_red)


def _on_bc(u, bc):
    """``u`` with the Dirichlet values imposed: every Newton iterate then meets
    them (the step is zero on those rows) and the residual is purely physical."""
    return u.at[bc.bc_rows].set(bc.bc_vals)


def _newton_traced(direction, res_norm, u0, opts):
    """Newton iteration with backtracking as ``lax.while_loop`` (jit / grad / vmap).

    ``direction(u)`` is the full-space Newton step at ``u`` and ``res_norm(u)``
    the norm of the reduced residual. Stops at ``opts.tol`` (absolute), at
    ``opts.rel_tol`` relative to the first residual, or after ``opts.max_iter``
    steps; a step is halved (``line_search_rho``) while it does not lower the
    residual, at most ``line_search_max_backtracks`` times.
    """
    r0 = res_norm(u0)

    def unconverged(r, it):
        return (r >= opts.tol) & ((it == 0) | (r >= opts.rel_tol * (r0 + 1e-30)))

    def cond(carry):
        _, r, it = carry
        return unconverged(r, it) & (it < opts.max_iter)

    def body(carry):
        u, r, it = carry
        du = direction(u)

        def shorter(ls):
            alpha, _, k = ls
            alpha = alpha * opts.line_search_rho
            return alpha, res_norm(u + alpha * du), k + 1

        alpha, r_new, _ = jax.lax.while_loop(
            lambda ls: ~(ls[1] < r) & (ls[2] < opts.line_search_max_backtracks),
            shorter, (np.ones(()), res_norm(u + du), 0))
        if opts.verbose:
            jax.debug.print("[reduced Newton] iter {}: |r| = {}, alpha = {}", it + 1, r_new, alpha)
        return u + alpha * du, r_new, it + 1

    u, _, _ = jax.lax.while_loop(cond, body, (u0, r0, 0))
    return u


def _newton_host(direction, res_norm, u0, opts):
    """:func:`_newton_traced` as a host loop, for linear solves that cannot be
    traced (assembled operator, rebuilt AMG hierarchy)."""
    u, r = u0, float(res_norm(u0))
    r0 = r
    for it in range(opts.max_iter):
        if r < opts.tol or (it > 0 and r < opts.rel_tol * (r0 + 1e-30)):
            break
        du = direction(u)
        alpha, r_new = 1.0, float(res_norm(u + du))
        for _ in range(opts.line_search_max_backtracks):
            if r_new < r:
                break
            alpha *= opts.line_search_rho
            r_new = float(res_norm(u + alpha * du))
        u, r = u + alpha * du, r_new
        if opts.verbose:
            print(f"[reduced Newton] iter {it + 1}: |r| = {r:.3e}, alpha = {alpha:.3g}")
    return u


def _make_reduced_side_solve(problem, bc, P, options, n_red, namespace, preconditioner=None,
                             matrix_property=MatrixProperty.SPD):
    """One side (forward/adjoint) of the reduced solve.

    ``matrix_property`` steers ``solver="auto"`` for a direct solve: SPD (CPU:
    CHOLMOD) for a linear problem, SYMMETRIC (CPU: LU) for Newton tangents,
    which lose definiteness past a limit point or under softening.

    Returns ``(solve, assembled)``: ``assembled=True`` means ``solve(K, b)``
    consumes the materialized reduced ``CSRMatrix``; ``False`` means
    ``solve(op, b)`` runs matrix-free Krylov on a LinearOperator.
    """
    from .preconditioners import AMGPreconditioner, LinearOperator
    if isinstance(options, DirectSolverOptions):
        # Explicit solver choices are trusted (as in create_solver); only
        # "auto" goes through backend detection.
        resolved = options if options.solver != "auto" else resolve_direct_solver(
            options, matrix_property, matrix_view=problem.matrix_view)
        fn = create_linear_solve_fn(resolved, cache_namespace=namespace)
        return (lambda K, b: fn(K, b, None)), True
    if isinstance(preconditioner, AMGPreconditioner) and preconditioner.rebuild_every != 0:
        # AMG rebuilt from each solve's assembled reduced operator (host build).
        import jax.scipy.sparse.linalg as jsla
        resolved = resolve_iterative_solver(options, MatrixProperty.SPD)
        name = resolved.solver
        krylov = getattr(jsla, name)

        kw = dict(tol=resolved.tol, atol=resolved.atol, maxiter=resolved.maxiter)
        if name == "gmres":
            kw["restart"] = resolved.restart or 50
        from .schur import amg_schur_solver
        schur_factor, schur_solve = amg_schur_solver(krylov, kw)

        def solve(K, b):
            pre = preconditioner.rebuild(K)
            if pre.split is not None:
                # macroscopic strains: AMG on the nodal block, global unknowns eliminated
                return schur_solve(K, pre, schur_factor(K, pre), b)
            x, _ = krylov(lambda v: K @ v, b, x0=np.zeros_like(b), M=pre(), **kw)
            return x
        return solve, True
    # KrylovSolverOptions: matrix-free (the preconditioner, if any, is built
    # from the LinearOperator the caller hands in)
    resolved = resolve_iterative_solver(options, MatrixProperty.SPD)
    fn = create_iterative_solve_fn(resolved, preconditioner=preconditioner)
    return (lambda op, b: fn(op, b, np.zeros_like(b))), False


def create_reduced_solver(problem, bc, projection, solver_options, adjoint_solver_options,
                          preconditioner=None, adjoint_preconditioner=None, newton_options=None):
    """Create the reduced solver for periodic boundary conditions.

    One call solves the system linearized at the initial guess,
    ``u = u0 + P x`` with ``(PᵀJP) x = -Pᵀr`` — the solution of a linear
    problem, and one Newton step of a nonlinear one. With ``newton_options``
    the step is repeated to convergence (backtracking on the reduced residual
    ``|Pᵀr|``), starting from the initial guess with the Dirichlet values
    imposed; the gradient is the adjoint at the converged state either way.

    ``KrylovSolverOptions`` runs fully matrix-free (three matvecs per Krylov
    iteration); a ``preconditioner(op) -> M`` sees the reduced operator (its
    values assembled on demand by colored probing). ``DirectSolverOptions``,
    and an :class:`~feax.solvers.preconditioners.AMGPreconditioner` that
    rebuilds its hierarchy, assemble the reduced operator ``PᵀJP``: its
    sparsity is the boolean triple product of the known patterns, its values
    come from colored probes of the matrix-free action (``num_colors`` matvecs,
    once per solve) — see :mod:`feax.asd`. Periodic operators are symmetric
    after symmetric elimination, so the adjoint reuses the same (assembled or
    matrix-free) operator.
    """
    from .preconditioners import AMGPreconditioner, LinearOperator
    P = projection
    for _role, _opts in (("forward", solver_options), ("adjoint", adjoint_solver_options)):
        if not isinstance(_opts, (KrylovSolverOptions, DirectSolverOptions)):
            raise TypeError(
                f"Reduced solver requires Krylov/Direct solver options for the "
                f"{_role} solve, got {type(_opts).__name__}.")
    if preconditioner is not None and isinstance(solver_options, DirectSolverOptions):
        raise ValueError("preconditioner has no effect with a direct forward solver.")
    if adjoint_preconditioner is not None and isinstance(adjoint_solver_options, DirectSolverOptions):
        raise ValueError("adjoint_preconditioner has no effect with a direct adjoint solver.")
    if adjoint_preconditioner is None and isinstance(adjoint_solver_options, KrylovSolverOptions):
        adjoint_preconditioner = preconditioner

    _validate_bc_pairing(P, bc)

    def _assembled_req(opts, pre):
        return (isinstance(opts, DirectSolverOptions)
                or (isinstance(pre, AMGPreconditioner) and pre.rebuild_every != 0))
    if _assembled_req(solver_options, preconditioner) or \
            _assembled_req(adjoint_solver_options, adjoint_preconditioner):
        return _create_assembled_reduced_solver(
            problem, bc, P, solver_options, adjoint_solver_options,
            preconditioner, adjoint_preconditioner, newton_options)

    # The reduced problem is Krylov, so the BC-applied tangent is supplied
    # matrix-free (a residual JVP) — no Jacobian assembly unless a
    # preconditioner reads the reduced operator's values. Periodic problems are
    # SPD after symmetric Dirichlet elimination, so the same matvec serves the
    # adjoint (Jᵀ = J).
    matfree_res_J = create_matfree_res_J_parametric(problem, symmetric=True)
    res_bc_parametric = create_res_bc_parametric(problem)

    _default_bc = bc

    resolved_solver_options = resolve_iterative_solver(solver_options, MatrixProperty.SPD)
    if adjoint_solver_options is solver_options:
        resolved_adjoint_options = resolved_solver_options
    else:
        resolved_adjoint_options = resolve_iterative_solver(adjoint_solver_options, MatrixProperty.SPD)

    fwd_linear_solve_fn = create_iterative_solve_fn(resolved_solver_options, preconditioner=preconditioner)
    if resolved_adjoint_options is resolved_solver_options and adjoint_preconditioner is preconditioner:
        adj_linear_solve_fn = fwd_linear_solve_fn
    else:
        adj_linear_solve_fn = create_iterative_solve_fn(
            resolved_adjoint_options, preconditioner=adjoint_preconditioner)

    # Lazy assembly of the reduced operator (colored probing, or the host
    # triple product for a wide pattern: feax.asd.reduced_assembler), only
    # built if a preconditioner asks the operator for its values.
    _assemble = None
    if preconditioner is not None or adjoint_preconditioner is not None:
        from ..asd import reduced_assembler
        _assemble = reduced_assembler(P, problem)

    def _reduced_operator(matvec, sol, traced_params, bc_arg, ts, transpose=False):
        return LinearOperator(
            matvec=matvec,
            assemble=None if _assemble is None else (
                lambda: _assemble(matvec, sol, traced_params, bc_arg, ts)),
            structure=None, problem=None, bc=bc_arg, transpose=transpose)

    def reduced_solve_fn(traced_params, initial_guess_full, effective_bc, ts):
        # One matfree pass returns the BC-applied residual and the tangent
        # matvec (J_bc @ w via JVP); the reduced operator is Pᵀ J_bc P.
        res_full, J_matvec = matfree_res_J(
            initial_guess_full, traced_params, effective_bc, ts
        )
        res_reduced = P.T @ res_full

        def J_reduced_matvec(v_reduced):
            return P.T @ J_matvec(P @ v_reduced)

        x0 = np.zeros(P.shape[1])
        sol_reduced = fwd_linear_solve_fn(
            _reduced_operator(J_reduced_matvec, initial_guess_full, traced_params,
                              effective_bc, ts), -res_reduced, x0)
        sol_full = initial_guess_full + P @ sol_reduced
        return sol_full, None

    def newton_solve_fn(traced_params, initial_guess_full, effective_bc, ts):
        u0 = _on_bc(initial_guess_full, effective_bc)
        return _newton_traced(
            lambda u: reduced_solve_fn(traced_params, u, effective_bc, ts)[0] - u,
            lambda u: np.linalg.norm(P.T @ res_bc_parametric(u, traced_params, effective_bc, ts)),
            u0, newton_options), None

    solve_fn = reduced_solve_fn if newton_options is None else newton_solve_fn

    @jax.custom_vjp
    def differentiable_solve(traced_params, initial_guess, effective_bc, ts):
        return solve_fn(traced_params, initial_guess, effective_bc, ts)[0]

    def f_fwd(traced_params, initial_guess, effective_bc, ts):
        sol = differentiable_solve(traced_params, initial_guess, effective_bc, ts)
        return sol, (traced_params, sol, initial_guess, effective_bc, ts)

    def f_bwd(res, v):
        traced_params, sol, initial_guess, effective_bc, ts = res

        # sol already includes initial_guess (total solution). Symmetric BC ⇒
        # J_bc is symmetric ⇒ Jᵀ = J, so the forward matvec serves the adjoint.
        _, J_matvec = matfree_res_J(sol, traced_params, effective_bc, ts)
        rhs_reduced = P.T @ v

        def adjoint_matvec(adjoint_reduced):
            return P.T @ J_matvec(P @ adjoint_reduced)

        x0_reduced = np.zeros_like(rhs_reduced)
        adjoint_reduced = adj_linear_solve_fn(
            _reduced_operator(adjoint_matvec, sol, traced_params, effective_bc, ts,
                              transpose=True),
            rhs_reduced, x0_reduced)

        adjoint_full = P @ adjoint_reduced

        # VJP of residual w.r.t. traced_params and bc
        u_total_list = problem.unflatten_fn_sol_list(sol)
        adjoint_list = problem.unflatten_fn_sol_list(adjoint_full)

        def res_fn(tp, bc_arg):
            dofs = jax.flatten_util.ravel_pytree(u_total_list)[0]
            return problem.unflatten_fn_sol_list(
                res_bc_parametric(dofs, tp, bc_arg, ts)
            )

        _, f_vjp = jax.vjp(res_fn, traced_params, effective_bc)
        vjp_iv, vjp_bc = f_vjp(adjoint_list)
        vjp_iv = jax.tree_util.tree_map(_safe_negate, vjp_iv)
        vjp_bc = jax.tree_util.tree_map(_safe_negate, vjp_bc)

        return (vjp_iv, None, vjp_bc, None)

    differentiable_solve.defvjp(f_fwd, f_bwd)

    from ..utils import zero_like_initial_guess
    default_initial_guess = zero_like_initial_guess(problem, bc)

    def solver_wrapper(traced_params, initial_guess=None, bc=None, traced_structure=None):
        effective_bc = bc if isinstance(bc, DirichletBC) else _default_bc
        ig = default_initial_guess if initial_guess is None else initial_guess
        return differentiable_solve(traced_params, ig, effective_bc, traced_structure)

    return solver_wrapper


def _create_assembled_reduced_solver(problem, bc, P, solver_options,
                                     adjoint_solver_options,
                                     preconditioner=None, adjoint_preconditioner=None,
                                     newton_options=None):
    """Reduced solver that ASSEMBLES ``PᵀJP`` (direct / rebuilt-AMG solves).

    Pattern: boolean triple product of the concrete ``P`` and the mesh
    connectivity (:func:`feax.asd.reduced_operator_pattern` — an exact
    superset). Values: colored probing of the matrix-free action
    ``v ↦ Pᵀ(J(Pv))`` (:func:`feax.asd.operator_assembler`,
    ``num_colors ≈ max row nnz`` matvecs per assembly) or, for a pattern too
    wide to probe, the triple product of the assembled ``J``
    (:func:`feax.asd.galerkin_assembler`). Runs eagerly (host
    orchestration); each solve re-materializes the current operator.
    """
    from ..asd import reduced_assembler

    matfree_res_J = create_matfree_res_J_parametric(problem, symmetric=True)
    res_bc_parametric = create_res_bc_parametric(problem)

    n_red = int(P.shape[1])
    assemble = reduced_assembler(P, problem)

    from .preconditioners import LinearOperator
    mp = MatrixProperty.SPD if newton_options is None else MatrixProperty.SYMMETRIC
    fwd_solve, fwd_assembled = _make_reduced_side_solve(
        problem, bc, P, solver_options, n_red, "reduced-forward", preconditioner, mp)
    if adjoint_solver_options is solver_options and adjoint_preconditioner is preconditioner:
        adj_solve, adj_assembled = fwd_solve, fwd_assembled
    else:
        adj_solve, adj_assembled = _make_reduced_side_solve(
            problem, bc, P, adjoint_solver_options, n_red, "reduced-adjoint", adjoint_preconditioner,
            mp)

    def _operator(sol_full, traced_params, effective_bc, ts):
        """``(residual, op)`` at ``sol_full``; ``op(assembled)`` is the reduced
        operator as a CSRMatrix, or as a LinearOperator whose values are
        assembled on demand."""
        res_full, J_matvec = matfree_res_J(sol_full, traced_params, effective_bc, ts)
        matvec = lambda v: P.T @ J_matvec(P @ v)
        materialize = lambda: assemble(matvec, sol_full, traced_params, effective_bc, ts)
        return res_full, lambda assembled: materialize() if assembled else LinearOperator(
            matvec=matvec, assemble=materialize)

    def reduced_solve_fn(traced_params, initial_guess_full, effective_bc, ts):
        res_full, op = _operator(initial_guess_full, traced_params, effective_bc, ts)
        res_reduced = P.T @ res_full
        sol_reduced = fwd_solve(op(fwd_assembled), -res_reduced)
        return initial_guess_full + P @ sol_reduced, None

    def newton_solve_fn(traced_params, initial_guess_full, effective_bc, ts):
        u0 = _on_bc(initial_guess_full, effective_bc)
        return _newton_host(
            lambda u: reduced_solve_fn(traced_params, u, effective_bc, ts)[0] - u,
            lambda u: np.linalg.norm(P.T @ res_bc_parametric(u, traced_params, effective_bc, ts)),
            u0, newton_options), None

    solve_fn = reduced_solve_fn if newton_options is None else newton_solve_fn

    @jax.custom_vjp
    def differentiable_solve(traced_params, initial_guess, effective_bc, ts):
        return solve_fn(traced_params, initial_guess, effective_bc, ts)[0]

    def f_fwd(traced_params, initial_guess, effective_bc, ts):
        sol = differentiable_solve(traced_params, initial_guess, effective_bc, ts)
        return sol, (traced_params, sol, effective_bc, ts)

    def f_bwd(res, v):
        traced_params, sol, effective_bc, ts = res

        # Symmetric BC elimination ⇒ PᵀJP symmetric ⇒ the adjoint reuses the
        # forward operator (assembled at the converged state, never stale).
        _, op = _operator(sol, traced_params, effective_bc, ts)
        rhs_reduced = P.T @ v
        adjoint_reduced = adj_solve(op(adj_assembled), rhs_reduced)
        adjoint_full = P @ adjoint_reduced

        u_total_list = problem.unflatten_fn_sol_list(sol)
        adjoint_list = problem.unflatten_fn_sol_list(adjoint_full)

        def res_fn(tp, bc_arg):
            dofs = jax.flatten_util.ravel_pytree(u_total_list)[0]
            return problem.unflatten_fn_sol_list(
                res_bc_parametric(dofs, tp, bc_arg, ts)
            )

        _, f_vjp = jax.vjp(res_fn, traced_params, effective_bc)
        vjp_iv, vjp_bc = f_vjp(adjoint_list)
        vjp_iv = jax.tree_util.tree_map(_safe_negate, vjp_iv)
        vjp_bc = jax.tree_util.tree_map(_safe_negate, vjp_bc)

        return (vjp_iv, None, vjp_bc, None)

    differentiable_solve.defvjp(f_fwd, f_bwd)

    from ..utils import zero_like_initial_guess
    default_initial_guess = zero_like_initial_guess(problem, bc)

    def solver_wrapper(traced_params, initial_guess=None, bc=None, traced_structure=None):
        effective_bc = bc if isinstance(bc, DirichletBC) else default_bc_ref
        ig = default_initial_guess if initial_guess is None else initial_guess
        return differentiable_solve(traced_params, ig, effective_bc, traced_structure)

    default_bc_ref = bc
    return solver_wrapper
