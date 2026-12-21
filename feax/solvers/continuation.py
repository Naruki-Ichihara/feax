"""Arc-length continuation of a displacement-driven equilibrium path.

A nonlinear problem loaded through its Dirichlet values, ``u = lam * u_bar`` on
the constrained dofs, is usually solved in steps of the load factor ``lam``.
That fails where the path turns back in ``lam`` (a snap-back): past such a
point there is no equilibrium at a larger ``lam`` nearby, and Newton's method
diverges. Arc-length continuation makes ``lam`` an unknown and prescribes the
length of the step along the path instead, so the path can be followed through
limit points in ``lam``.

The unknowns are the reduced dofs ``x`` of a projection ``P`` (``u = P x`` off
the Dirichlet rows; pass the identity-like ``P`` of
:func:`feax.flat.pbc.prolongation_matrix_from_node_pairs` with no pairs for a
problem without periodicity) and ``lam``. With the reduced residual
``R(x, lam) = Pᵀ r`` and ``q = dR/dlam``, every iteration solves two systems
with the reduced tangent ``K = PᵀJP``,

    K a = -R,        K b = -q,

and the constraint fixes the change of ``lam``. The predictor is the tangent
of the path, ``(b, 1)`` scaled to the arc length ``ds``; the corrector keeps
the increment of the step on the sphere of that radius (Crisfield),

    |dx|^2 + psi^2 dlam^2 = ds^2,

taking, of the two roots of this quadratic in the change of ``lam``, the one
whose increment points most nearly along the current one. A plane normal to
the predictor would be linear, but near a sharp snap-back it can meet the path
again on a far branch and the corrector then jumps there; the sphere bounds
every step. A step whose quadratic has no real root has failed: shorten it.

The driver runs on
the host (operator assembly, preconditioner builds and the adaptive step
control of the caller); the residual, the tangent action and the Krylov
iterations are JAX programs.
"""
from dataclasses import dataclass
from typing import Any, Callable, NamedTuple, Optional

import jax
import jax.numpy as np
import numpy as onp

from ..assembler import create_matfree_res_J_parametric, get_res
from .common import create_direct_factorizer
from .options import (
    DirectSolverOptions,
    KrylovSolverOptions,
    MatrixProperty,
    resolve_direct_solver,
    resolve_iterative_solver,
)
from .reduced import _make_reduced_side_solve, _validate_bc_pairing
from .schur import amg_schur_solver


@dataclass(frozen=True)
class ArcLengthOptions:
    """Controls of :func:`create_arclength_solver`.

    Parameters
    ----------
    tol : float, default 1e-6
        A step has converged when ``|R| <= tol * |q| * max(|lam|, |dlam0|)``:
        the reduced residual against the reduced force that the current load
        (or, at the start, the predictor) puts on the free dofs.
    atol : float, default 0.0
        Absolute alternative: converged when ``|R| <= atol``.
    max_iter : int, default 12
        Corrector iterations before the step is given up.
    psi : float, optional
        Weight of ``lam`` in the arc length. ``None`` (default) takes
        ``|dx/dlam|`` of the first step, so that ``x`` and ``lam`` contribute
        equally there; ``0`` measures the displacements alone.
    verbose : bool, default False
        Print the residual of every corrector iteration.
    """
    tol: float = 1e-6
    atol: float = 0.0
    max_iter: int = 12
    psi: Optional[float] = None
    verbose: bool = False


class ArcLengthState(NamedTuple):
    """A point of the path and the step that led to it.

    ``u``: full dof vector. ``lam``: load factor. ``dx``, ``dlam``: the last
    converged increment (reduced dofs, load factor), which gives the next
    predictor its direction; ``None`` / ``0`` before the first step. ``psi``:
    the arc-length weight in use. ``converged``, ``iterations``: of the step
    that produced this state.
    """
    u: Any
    lam: float
    dx: Any = None
    dlam: float = 0.0
    psi: Optional[float] = None
    converged: bool = True
    iterations: int = 0


class ArcLengthSolver:
    """Returned by :func:`create_arclength_solver`."""

    def __init__(self, problem, bc, P, linearize, residual_and_load, options, traced_structure):
        self.problem, self.bc, self.projection = problem, bc, P
        self.options = options
        self.traced_structure = traced_structure
        self._linearize = linearize
        self._residual_and_load = residual_and_load
        self._unit = onp.zeros(P.shape[0])
        self._unit[onp.asarray(bc.bc_rows)] = onp.asarray(bc.bc_vals)

    def init(self, u=None, lam: float = 0.0) -> ArcLengthState:
        """The starting point: ``u`` (default zero) at load factor ``lam``."""
        u = np.zeros(self.projection.shape[0]) if u is None else np.asarray(u)
        return ArcLengthState(u=u, lam=float(lam))

    def bc_at(self, lam):
        """The Dirichlet condition at load factor ``lam``."""
        return self.bc.replace_vals(lam * self.bc.bc_vals)

    def residual(self, traced_params, u, lam):
        """``(R, q)``: the reduced residual and its derivative ``dR/dlam`` at
        ``u`` (which carries ``lam`` times the unit values on the Dirichlet rows)."""
        return self._residual_and_load(traced_params, u, self.traced_structure)

    def step(self, traced_params, state: ArcLengthState, ds: float) -> ArcLengthState:
        """One arc-length step of length ``ds`` from ``state``.

        Returns the new state; if its ``converged`` is False it is the last
        iterate, not a point of the path: retry from ``state`` with a smaller
        ``ds``.
        """
        opts, P = self.options, self.projection
        unit = np.asarray(self._unit)
        ts = self.traced_structure

        def tangent_solves(u, lam, rhs_list):
            solve = self._linearize(u, traced_params, self.bc_at(lam), ts)
            return [solve(rhs) for rhs in rhs_list]

        # Predictor: along the tangent (b, 1) of the path, in the direction of the last step.
        _, q = self._residual_and_load(traced_params, state.u, ts)
        (b,) = tangent_solves(state.u, state.lam, [-q])
        psi = state.psi
        if psi is None:
            psi = float(np.linalg.norm(b)) if opts.psi is None else float(opts.psi)
        norm = float(np.sqrt(b @ b + psi ** 2))
        dlam0 = ds / norm
        if state.dx is not None and float(state.dx @ b) + psi ** 2 * state.dlam < 0.0:
            dlam0 = -dlam0
        dx0 = dlam0 * b

        dx, dlam = dx0, dlam0
        converged, it = False, 0
        for it in range(1, opts.max_iter + 1):
            u = state.u + P @ dx + dlam * unit
            lam = state.lam + dlam
            R, q = self._residual_and_load(traced_params, u, ts)
            r_norm, q_norm = float(np.linalg.norm(R)), float(np.linalg.norm(q))
            ref = q_norm * max(abs(lam), abs(dlam0))
            if opts.verbose:
                print(f"[arc-length] iter {it}: |R| = {r_norm:.3e} (ref {ref:.3e}), lam = {lam:.6g}")
            if not onp.isfinite(r_norm):
                break
            if r_norm <= opts.atol or r_norm <= opts.tol * ref:
                converged = True
                break
            if it == opts.max_iter:
                break
            a, b = tangent_solves(u, lam, [-R, -q])
            # keep (dx, dlam) on the sphere of radius ds: a quadratic in the change of lam
            w = dx + a
            qa = float(b @ b) + psi ** 2
            qb = 2.0 * (float(w @ b) + psi ** 2 * dlam)
            qc = float(w @ w) + psi ** 2 * dlam ** 2 - ds ** 2
            disc = qb * qb - 4.0 * qa * qc
            if disc >= 0.0:
                roots = [(-qb + sgn * disc ** 0.5) / (2.0 * qa) for sgn in (1.0, -1.0)]
                # the root whose increment turns least from the current one
                ddlam = max(roots, key=lambda r: float(dx @ (w + r * b)) + psi ** 2 * dlam * (dlam + r))
            else:
                # The sphere misses the linearized path. Near a limit point both tangent
                # solves are large and nearly parallel (the near-null mode), so the
                # quadratic has no real root although the step is fine: fall back to the
                # linearized constraint (Ramm's updated normal plane), the correction
                # orthogonal to the current increment, which cancels that mode.
                denom = float(dx @ b) + psi ** 2 * dlam
                if denom == 0.0:
                    break
                ddlam = -float(dx @ a) / denom
            dx = w + ddlam * b
            dlam = dlam + ddlam

        return ArcLengthState(u=state.u + P @ dx + dlam * unit, lam=state.lam + dlam,
                              dx=dx, dlam=dlam, psi=psi, converged=converged, iterations=it)


def create_arclength_solver(problem, bc, projection, solver_options=None, preconditioner=None,
                            options: Optional[ArcLengthOptions] = None,
                            traced_structure=None) -> ArcLengthSolver:
    """Arc-length continuation for a problem loaded through its Dirichlet values.

    Parameters
    ----------
    problem : Problem
    bc : DirichletBC
        The Dirichlet condition at load factor 1: at load factor ``lam`` the
        prescribed values are ``lam * bc.bc_vals`` (rows whose value is zero
        stay fixed).
    projection : BCOO
        Prolongation ``P`` of the reduced solve (periodic node pairs,
        macroscopic strains, ...).
    solver_options : DirectSolverOptions or KrylovSolverOptions, optional
        Linear solver of the reduced tangent. Default: ``DirectSolverOptions()``,
        resolved to a symmetric indefinite factorization (LDLT with cuDSS), since
        past a limit point the tangent is indefinite. For the same reason a
        Krylov solver should be ``gmres`` (``cg`` needs a positive definite
        operator), and an explicitly chosen direct solver must not be Cholesky.
    preconditioner : optional
        As for ``create_solver(projection=...)``. An
        :class:`~feax.solvers.preconditioners.AMGPreconditioner` that rebuilds
        is rebuilt once per iteration and shared by its two solves.
    options : ArcLengthOptions, optional
    traced_structure : TracedStructure, optional

    Returns
    -------
    ArcLengthSolver
        ``state = solver.init()``, then ``state = solver.step(traced_params,
        state, ds)`` repeatedly; ``state.lam`` is the load factor and
        ``state.u`` the dofs. ``solver.residual(traced_params, state.u,
        state.lam)`` gives ``(R, q)``. Halve ``ds`` and retry from the previous
        state when a step does not converge.

    Examples
    --------
    >>> arc = fe.create_arclength_solver(problem, bc_unit, P, fe.DirectSolverOptions())
    >>> state, ds = arc.init(), 0.01
    >>> while state.lam < 1.0:
    ...     new = arc.step(tp, state, ds)
    ...     if new.converged:
    ...         state = new
    ...     else:
    ...         ds *= 0.5
    """
    from ..asd import reduced_assembler
    from .preconditioners import AMGPreconditioner, LinearOperator

    P = projection
    options = ArcLengthOptions() if options is None else options
    solver_options = DirectSolverOptions() if solver_options is None else solver_options
    if not isinstance(solver_options, (DirectSolverOptions, KrylovSolverOptions)):
        raise TypeError("solver_options must be DirectSolverOptions or KrylovSolverOptions, "
                        f"got {type(solver_options).__name__}.")
    _validate_bc_pairing(P, bc)
    # The tangent is symmetric but indefinite past a limit point: an automatic
    # direct solver must not be a Cholesky factorization.
    if isinstance(solver_options, DirectSolverOptions) and solver_options.solver == "auto":
        solver_options = resolve_direct_solver(
            solver_options, MatrixProperty.SYMMETRIC, matrix_view=problem.matrix_view)

    n_red = int(P.shape[1])
    bc_rows = np.asarray(bc.bc_rows)
    unit = np.zeros(P.shape[0]).at[bc_rows].set(bc.bc_vals)
    matfree_res_J = create_matfree_res_J_parametric(problem, symmetric=True)
    amg_rebuild = isinstance(preconditioner, AMGPreconditioner) and preconditioner.rebuild_every != 0
    needs_values = isinstance(solver_options, DirectSolverOptions) or preconditioner is not None
    assemble = reduced_assembler(P, problem) if needs_values else None
    # A direct solver (resolved above) keeps one factorization for the whole
    # path: analyzed once, re-factorized at every linearization and shared by
    # the right-hand sides of that linearization.
    factor = (create_direct_factorizer(solver_options)
              if isinstance(solver_options, DirectSolverOptions) else None)
    side_solve, _ = _make_reduced_side_solve(
        problem, bc, P, solver_options, n_red, "arclength", None if amg_rebuild else preconditioner)

    def raw_residual(u, traced_params, ts):
        return jax.flatten_util.ravel_pytree(
            get_res(problem, problem.unflatten_fn_sol_list(u), traced_params, ts))[0]

    @jax.jit
    def residual_and_load(traced_params, u, ts):
        """``(Pᵀ r, Pᵀ dr/dlam)`` off the Dirichlet rows; ``dr/dlam`` is the
        action of the tangent on the unit Dirichlet values."""
        r, dr = jax.jvp(lambda v: raw_residual(v, traced_params, ts), (u,), (unit,))
        free = lambda v: v.at[bc_rows].set(0.0)
        return P.T @ free(r), P.T @ free(dr)

    # Each iteration linearizes at a new state. The pieces are compiled once and
    # reused; only a host-side assembly or hierarchy build stays outside.
    def reduced_matvec(u, traced_params, bc_arg, ts):
        _, J_mv = matfree_res_J(u, traced_params, bc_arg, ts)
        return lambda v: P.T @ J_mv(P @ v)

    def assemble_at(u, traced_params, bc_arg, ts):
        return assemble(reduced_matvec(u, traced_params, bc_arg, ts), u, traced_params, bc_arg, ts)

    traceable = assemble is None or assemble.traceable
    if assemble is not None and traceable:
        assemble_at = jax.jit(assemble_at)

    if amg_rebuild:
        import jax.scipy.sparse.linalg as jsla
        resolved = resolve_iterative_solver(solver_options, MatrixProperty.SPD)
        kw = dict(tol=resolved.tol, atol=resolved.atol, maxiter=resolved.maxiter)
        if resolved.solver == "gmres":
            kw["restart"] = resolved.restart or 50
        krylov = getattr(jsla, resolved.solver)

        @jax.jit
        def amg_solve(K, hierarchy, rhs):
            # the hierarchy is an argument: a rebuild with the same level sizes
            # reuses the compiled solve
            return krylov(lambda v: K @ v, rhs, x0=np.zeros_like(rhs), M=hierarchy(), **kw)[0]

        # macroscopic strains: AMG on the nodal block, the few global unknowns
        # eliminated exactly (feax.solvers.schur)
        schur_factor, schur_solve = amg_schur_solver(krylov, kw)

    @jax.jit
    def matfree_solve(u, traced_params, bc_arg, ts, rhs):
        matvec = reduced_matvec(u, traced_params, bc_arg, ts)
        op = LinearOperator(matvec=matvec, assemble=None if assemble is None else (
            lambda: assemble(matvec, u, traced_params, bc_arg, ts)))
        return side_solve(op, rhs)

    def linearize(u, traced_params, bc_arg, ts):
        """``solve(rhs) = (PᵀJP)⁻¹ rhs`` at ``u``, the operator (and a rebuilt
        AMG hierarchy) prepared once for all right-hand sides."""
        if amg_rebuild:
            K = assemble_at(u, traced_params, bc_arg, ts)
            hierarchy = preconditioner.rebuild(K)
            if hierarchy.split is not None:
                state = schur_factor(K, hierarchy)
                return lambda rhs: schur_solve(K, hierarchy, state, rhs)
            return lambda rhs: amg_solve(K, hierarchy, rhs)
        if factor is not None:                          # direct solver
            return factor(assemble_at(u, traced_params, bc_arg, ts))
        if traceable:                                   # matrix-free Krylov, compiled whole
            return lambda rhs: matfree_solve(u, traced_params, bc_arg, ts, rhs)
        matvec = reduced_matvec(u, traced_params, bc_arg, ts)
        op = LinearOperator(matvec=matvec, assemble=lambda: assemble(
            matvec, u, traced_params, bc_arg, ts))
        return lambda rhs: side_solve(op, rhs)

    return ArcLengthSolver(problem, bc, P, linearize, residual_and_load, options, traced_structure)


__all__ = ["ArcLengthOptions", "ArcLengthState", "ArcLengthSolver", "create_arclength_solver"]
