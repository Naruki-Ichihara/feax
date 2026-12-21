"""Arc-length continuation driven by user residual and tangent functions.

:func:`feax.create_arclength_solver` linearizes through feax's own assembly of
the problem (``get_res`` and the element-wise Jacobian). A problem whose energy
couples elements in other ways — :class:`feax.experimental.SmoothedStrainProblem`,
a nonlocal term, a model assembled outside feax — has its own residual and
tangent. :func:`arclength_solver` builds the same
:class:`~feax.solvers.continuation.ArcLengthSolver` (same predictor/corrector,
same step control by the caller) from those functions:

* ``residual(u, traced_params)``: the full residual (internal minus external
  forces) at the full dof vector ``u``, no boundary conditions applied. The
  load is the Dirichlet values: ``q = dR/dlam`` is its derivative along the unit
  Dirichlet values (one JVP).
* ``tangent(u, traced_params)``: the reduced tangent ``PᵀK_bcP`` as a
  :class:`~feax.csr.CSRMatrix`, Dirichlet rows and columns set to identity
  (e.g. ``problem.tangent_assembler(bc, projection=P).assemble``), solved with
  ``solver_options``; or
* ``linearize(u, traced_params)``: returns ``solve(rhs)`` for the reduced
  tangent at ``u`` — anything else (a matrix-free Krylov solve, a Schur
  elimination, ...).
"""
from typing import Callable, Optional

import functools

import jax
import jax.numpy as np
import numpy as onp

from ..solvers.continuation import ArcLengthOptions, ArcLengthSolver
from ..solvers.reduced import _validate_bc_pairing
from ..solvers.common import create_direct_factorizer
from ..solvers.options import (
    DirectSolverOptions,
    KrylovSolverOptions,
    MatrixProperty,
    resolve_direct_solver,
)
from ..problem import MatrixView


def reduced_residual_and_load(residual: Callable, bc, projection) -> Callable:
    """``(traced_params, u, ts) -> (Pᵀ r, Pᵀ dr/dlam)`` off the Dirichlet rows, for
    the full ``residual(u, traced_params)`` (jitted). ``dr/dlam`` is the action of
    the tangent on the unit Dirichlet values ``bc.bc_vals``."""
    P = projection
    bc_rows = np.asarray(bc.bc_rows)
    unit = np.zeros(P.shape[0]).at[bc_rows].set(bc.bc_vals)
    # The residual is an argument of the compiled function, not a constant of it:
    # a Partial (e.g. SmoothedStrainProblem.residual_function()) carries its
    # mesh-sized arrays as leaves.
    res = residual if isinstance(residual, jax.tree_util.Partial) else jax.tree_util.Partial(residual)

    @jax.jit
    def impl(res, P, traced_params, u):
        r, dr = jax.jvp(lambda v: res(v, traced_params), (u,), (unit,))
        free = lambda v: v.at[bc_rows].set(0.0)
        return P.T @ free(r), P.T @ free(dr)

    def residual_and_load(traced_params, u, ts=None):
        return impl(res, P, traced_params, u)

    return residual_and_load


def krylov_linearizer(tangent: Callable, options: KrylovSolverOptions,
                      preconditioner: Optional[Callable] = None) -> Callable:
    """``linearize(u, traced_params) -> solve`` by a Krylov method (``gmres``
    unless ``options.solver`` says otherwise; the tangent is indefinite past a
    limit point) on the assembled ``tangent``.

    ``preconditioner(K, u, traced_params)``, if given, returns ``M`` with ``M(v)``
    approximating ``K⁻¹ v``. ``M`` must be a pytree (e.g. a
    :class:`jax.tree_util.Partial`, or an AMG hierarchy) so that the compiled
    solve is reused across linearizations.
    """
    import jax.scipy.sparse.linalg as jsla
    name = "gmres" if options.solver in (None, "auto") else options.solver
    krylov = getattr(jsla, name)
    kw = dict(tol=options.tol, atol=options.atol, maxiter=options.maxiter)
    if name == "gmres":
        kw["restart"] = getattr(options, "restart", None) or 50

    @jax.jit
    def solve(K, M, rhs):
        return krylov(lambda v: K @ v, rhs, x0=np.zeros_like(rhs), M=M, **kw)[0]

    def linearize(u, traced_params):
        K = tangent(u, traced_params)
        M = None if preconditioner is None else preconditioner(K, u, traced_params)
        return lambda rhs: solve(K, M, rhs)

    return linearize


def amg_linearizer(tangent: Callable, preconditioner, options: Optional[KrylovSolverOptions] = None,
                   *, build: Optional[Callable] = None, log=None,
                   right: bool = False, elimination: str = "exact") -> Callable:
    """``linearize(u, traced_params) -> solve`` by GMRES on the assembled
    ``tangent``, preconditioned by AMG rebuilt at every linearization.

    The hierarchy is rebuilt from ``build(u, traced_params)`` (a CSR matrix of
    the same reduced size, e.g. the element-wise tangent when ``tangent`` is a
    smoothed one) or, by default, from the tangent itself. ``preconditioner``
    is an :class:`~feax.AMGPreconditioner`, e.g. from
    :func:`feax.amg_from_matrix` (``operator=`` the tangent's pattern). With
    macroscopic strains (``preconditioner.split``) they are eliminated
    exactly: one nodal GMRES per global unknown per linearization, then one
    per right-hand side (:func:`feax.solvers.schur.amg_schur_solver`).

    ``log``: ``True`` (print) or a callable taking one line of text. Each
    linearization and each solve then reports its operator applications
    (``matvecs``: Krylov iterations over all restarts; the elimination's solves
    run batched, counted once), wall time and, for a solve, the
    relative residual ``|K x - rhs| / |rhs|`` — e.g. to see GMRES stall on an
    indefinite tangent past a limit point. Costs one host callback per
    iteration and one extra product per solve.

    ``right=True`` preconditions from the right: the Krylov method runs on
    ``v -> K(M(v))`` without ``M`` and the solution is ``M(y)``, so ``tol`` bounds
    the true residual ``|K x - rhs| / |rhs|``. (``jax.scipy.sparse.linalg.gmres``
    with ``M`` stops when ``|M r|`` falls below ``tol |rhs|``, preconditioned
    against unpreconditioned: when ``|M rhs|`` is already below ``tol |rhs|`` it
    returns zero without iterating, and in general the true residual it reaches
    depends on the scale of ``M``.)

    ``elimination`` (with macroscopic strains only): ``"exact"`` eliminates
    them as above, by inner Krylov solves on the nodal block. ``"cycle"``
    eliminates them approximately inside the preconditioner instead —
    ``Kpp⁻¹`` replaced by one AMG cycle, ``S = Kgg - Kgp M Kpg`` — and runs one
    GMRES on the whole reduced tangent, always right-preconditioned. No inner
    solves: a linearization costs ``n_g`` cycles instead of ``n_g`` nodal
    GMRES solves, and a nearly singular tangent (a limit or turning point,
    where the inner solves stagnate) is left to the one outer GMRES.
    """
    if elimination not in ("exact", "cycle"):
        raise ValueError(f"elimination must be 'exact' or 'cycle', got {elimination!r}")
    if elimination == "cycle":
        right = True
    import time
    import jax.scipy.sparse.linalg as jsla
    from ..solvers.schur import amg_schur_solver
    options = KrylovSolverOptions(solver="gmres", tol=1e-8, atol=0.0, maxiter=2000) \
        if options is None else options
    name = "gmres" if options.solver in (None, "auto") else options.solver
    krylov = getattr(jsla, name)
    kw = dict(tol=options.tol, atol=options.atol, maxiter=options.maxiter)
    if name == "gmres":
        kw["restart"] = options.restart or 50
    emit = functools.partial(print, flush=True) if log is True else log
    counter = [0]
    if right:
        left = krylov

        def krylov(A, b, x0=None, M=None, **k):
            if M is None:
                return left(A, b, x0=x0, **k)
            y, info = left(lambda v: A(M(v)), b, x0=np.zeros_like(b), **k)
            return M(y), info

    if emit is not None:
        base = krylov

        def _tick():
            counter[0] += 1

        def krylov(A, b, **k):
            def op(v):
                jax.debug.callback(_tick)
                return A(v)
            return base(op, b, **k)

    schur_factor, schur_solve = amg_schur_solver(krylov, kw)

    @jax.jit
    def cycle_factor(K, pre):
        _, Kpg, Kgp, Kgg = pre.split.split(K)
        Z = jax.vmap(pre.nodal(), in_axes=1, out_axes=1)(Kpg)
        return Z, np.linalg.inv(Kgg - Kgp @ Z), Kgp

    @jax.jit
    def cycle_solve(K, pre, state, rhs):
        sp, Mp = pre.split, pre.nodal()
        Z, S_inv, Kgp = state

        def M(r):
            y = Mp(r[sp.p])
            x_g = S_inv @ (r[sp.g] - Kgp @ y)
            # unique scatters: gmres transposes its operator, M included
            return (np.zeros_like(r).at[sp.p].set(y - Z @ x_g, unique_indices=True)
                    .at[sp.g].set(x_g, unique_indices=True))
        return krylov(lambda v: K @ v, rhs, x0=np.zeros_like(rhs), M=M, **kw)[0]

    @jax.jit
    def plain_solve(K, pre, rhs):
        return krylov(lambda v: K @ v, rhs, x0=np.zeros_like(rhs), M=pre(), **kw)[0]

    @jax.jit
    def rel_residual(K, x, rhs):
        return np.linalg.norm(K @ x - rhs) / np.maximum(np.linalg.norm(rhs), 1e-300)

    def logged(K, raw):
        def solve(rhs):
            n0, t0 = counter[0], time.perf_counter()
            x = jax.block_until_ready(raw(rhs))
            jax.effects_barrier()
            r = float(rel_residual(K, x, rhs))
            emit(f"    [amg] solve: {counter[0] - n0} matvecs, rel.res {r:.2e}, "
                 f"{time.perf_counter() - t0:.1f} s")
            return x
        return solve

    def linearize(u, traced_params):
        t0 = time.perf_counter()
        K = tangent(u, traced_params)
        B = K if build is None else build(u, traced_params)
        if emit is not None:
            jax.block_until_ready(B)
            emit(f"    [amg] tangent assembled, {time.perf_counter() - t0:.1f} s")
        pre = preconditioner.rebuild(B)
        if emit is not None:
            sizes = ", ".join(str(int(l.A.shape[0])) for l in pre.hierarchy.levels)
            emit(f"    [amg] hierarchy rebuilt ({len(pre.hierarchy.levels)} levels: {sizes}), "
                 f"{time.perf_counter() - t0:.1f} s")
        if pre.split is None:
            raw = lambda rhs: plain_solve(K, pre, rhs)
        elif elimination == "cycle":
            state = cycle_factor(K, pre)
            if emit is not None:
                jax.block_until_ready(state)
                emit(f"    [amg] linearize: {pre.split.n_g} globals by one cycle each, "
                     f"{time.perf_counter() - t0:.1f} s")
            raw = lambda rhs: cycle_solve(K, pre, state, rhs)
        else:
            n0 = counter[0]
            state = schur_factor(K, pre)
            if emit is not None:
                jax.block_until_ready(state)
                jax.effects_barrier()
                emit(f"    [amg] linearize: {counter[0] - n0} matvecs (elimination of "
                     f"{pre.split.n_g} globals), {time.perf_counter() - t0:.1f} s")
            raw = lambda rhs: schur_solve(K, pre, state, rhs)
        return raw if emit is None else logged(K, raw)

    return linearize


def direct_linearizer(tangent: Callable, options: Optional[DirectSolverOptions] = None
                      ) -> Callable:
    """``linearize(u, traced_params) -> solve`` by one direct factorization per
    linearization, kept across the path (cuDSS: analyzed once, re-factorized).
    ``"auto"`` resolves to a symmetric indefinite factorization."""
    options = DirectSolverOptions() if options is None else options
    if options.solver == "auto":
        options = resolve_direct_solver(options, MatrixProperty.SYMMETRIC, MatrixView.FULL)
    factor = create_direct_factorizer(options)
    return lambda u, traced_params: factor(tangent(u, traced_params))


def arclength_solver(bc, projection, residual: Callable, *, tangent: Optional[Callable] = None,
                     linearize: Optional[Callable] = None, solver_options=None,
                     preconditioner: Optional[Callable] = None,
                     options: Optional[ArcLengthOptions] = None,
                     problem=None) -> ArcLengthSolver:
    """Arc-length continuation from a residual and a tangent (or linearization).

    Parameters
    ----------
    bc : DirichletBC
        The Dirichlet condition at load factor 1 (prescribed values
        ``lam * bc.bc_vals`` at load factor ``lam``).
    projection : BCOO
        Prolongation ``P`` of the reduced unknowns.
    residual : callable
        ``residual(u, traced_params)`` — full residual, no BCs applied. Pass a
        :class:`jax.tree_util.Partial` holding its arrays (e.g.
        ``SmoothedStrainProblem.residual_function()``) so they are arguments of
        the compiled residual rather than constants compiled into it.
    tangent : callable, optional
        ``tangent(u, traced_params) -> CSRMatrix`` of the reduced, BC-applied
        tangent ``PᵀK_bcP``, solved with ``solver_options``.
    linearize : callable, optional
        ``linearize(u, traced_params) -> solve(rhs)``; replaces ``tangent``.
    solver_options : DirectSolverOptions or KrylovSolverOptions, optional
        For ``tangent``. Default: a direct symmetric indefinite factorization.
    preconditioner : callable, optional
        For a Krylov solve: see :func:`krylov_linearizer`.
    options : ArcLengthOptions, optional
    problem : optional
        Kept on the solver for reference only.

    Returns
    -------
    ArcLengthSolver
        As from :func:`feax.create_arclength_solver`: ``init()``, then
        ``step(traced_params, state, ds)``.
    """
    if (tangent is None) == (linearize is None):
        raise ValueError("give exactly one of tangent and linearize")
    if linearize is None:
        if isinstance(solver_options, KrylovSolverOptions):
            linearize = krylov_linearizer(tangent, solver_options, preconditioner)
        elif solver_options is None or isinstance(solver_options, DirectSolverOptions):
            if preconditioner is not None:
                raise ValueError("a preconditioner needs KrylovSolverOptions")
            linearize = direct_linearizer(tangent, solver_options)
        else:
            raise TypeError("solver_options must be DirectSolverOptions or KrylovSolverOptions, "
                            f"got {type(solver_options).__name__}")
    user_linearize = linearize
    options = ArcLengthOptions() if options is None else options
    _validate_bc_pairing(projection, bc)
    if onp.asarray(bc.bc_rows).size == 0:
        raise ValueError("arc-length continuation is loaded through the Dirichlet values: "
                         "bc has no rows")
    return ArcLengthSolver(
        problem, bc, projection,
        lambda u, traced_params, bc_arg, ts: user_linearize(u, traced_params),
        reduced_residual_and_load(residual, bc, projection), options, None)


__all__ = [
    "arclength_solver",
    "reduced_residual_and_load",
    "direct_linearizer",
    "amg_linearizer",
    "krylov_linearizer",
]
