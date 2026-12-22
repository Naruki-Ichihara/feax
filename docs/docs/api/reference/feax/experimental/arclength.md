---
sidebar_label: arclength
title: feax.experimental.arclength
---

Arc-length continuation driven by user residual and tangent functions.

:func:`feax.create_arclength_solver` linearizes through feax&#x27;s own assembly of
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
  :class:``6, Dirichlet rows and columns set to identity
  (e.g. ``problem.tangent_assembler(bc, projection=P).assemble``), solved with
  ``solver_options``; or
* ``linearize(u, traced_params)``: returns ``solve(rhs)`` for the reduced
  tangent at ``u`` — anything else (a matrix-free Krylov solve, a Schur
  elimination, ...).

#### reduced\_residual\_and\_load

```python
def reduced_residual_and_load(residual: Callable, bc, projection) -> Callable
```

``(traced_params, u, ts) -&gt; (Pᵀ r, Pᵀ dr/dlam)`` off the Dirichlet rows, for
the full ``residual(u, traced_params)`` (jitted). ``dr/dlam`` is the action of
the tangent on the unit Dirichlet values ``bc.bc_vals``.

#### krylov\_linearizer

```python
def krylov_linearizer(tangent: Callable,
                      options: KrylovSolverOptions,
                      preconditioner: Optional[Callable] = None) -> Callable
```

``linearize(u, traced_params) -&gt; solve`` by a Krylov method (``gmres``
unless ``options.solver`` says otherwise; the tangent is indefinite past a
limit point) on the assembled ``tangent``.

``preconditioner(K, u, traced_params)``, if given, returns ``M`` with ``M(v)``
approximating ``K⁻¹ v``. ``M`` must be a pytree (e.g. a
:class:``8, or an AMG hierarchy) so that the compiled
solve is reused across linearizations.

#### amg\_linearizer

```python
def amg_linearizer(tangent: Callable,
                   preconditioner,
                   options: Optional[KrylovSolverOptions] = None,
                   *,
                   build: Optional[Callable] = None,
                   log=None,
                   right: bool = False,
                   elimination: str = "exact") -> Callable
```

``linearize(u, traced_params) -&gt; solve`` by GMRES on the assembled
``tangent``, preconditioned by AMG rebuilt at every linearization.

The hierarchy is rebuilt from ``build(u, traced_params)`` (a CSR matrix of
the same reduced size, e.g. the element-wise tangent when ``tangent`` is a
smoothed one) or, by default, from the tangent itself. ``preconditioner``
is an :class:``0, e.g. from
:func:``1 (``operator=`` the tangent&#x27;s pattern). With
macroscopic strains (``preconditioner.split``) they are eliminated
exactly: one nodal GMRES per global unknown per linearization, then one
per right-hand side (:func:``6).

``log``: ``True`` (print) or a callable taking one line of text. Each
linearization and each solve then reports its operator applications
(``matvecs``: Krylov iterations over all restarts; the elimination&#x27;s solves
run batched, counted once), wall time and, for a solve, the
relative residual ``|K x - rhs| / |rhs|`` — e.g. to see GMRES stall on an
indefinite tangent past a limit point. Costs one host callback per
iteration and one extra product per solve.

``right=True`` preconditions from the right: the Krylov method runs on
``v -&gt; K(M(v))`` without ``M`` and the solution is ``M(y)``, so ``tol`` bounds
the true residual ``|K x - rhs| / |rhs|``. (``jax.scipy.sparse.linalg.gmres``
with ``M`` stops when ``|M r|`` falls below ``tol |rhs|``, preconditioned
against unpreconditioned: when ``|M rhs|`` is already below ``tol |rhs|`` it
returns zero without iterating, and in general the true residual it reaches
depends on the scale of ``M``.)

``elimination`` (with macroscopic strains only): ``&quot;exact&quot;`` eliminates
them as above, by inner Krylov solves on the nodal block. ``&quot;cycle&quot;``
eliminates them approximately inside the preconditioner instead —
``Kpp⁻¹`` replaced by one AMG cycle, ``S = Kgg - Kgp M Kpg`` — and runs one
GMRES on the whole reduced tangent, always right-preconditioned. No inner
solves: a linearization costs ``n_g`` cycles instead of ``n_g`` nodal
GMRES solves, and a nearly singular tangent (a limit or turning point,
where the inner solves stagnate) is left to the one outer GMRES.

#### direct\_linearizer

```python
def direct_linearizer(
        tangent: Callable,
        options: Optional[DirectSolverOptions] = None) -> Callable
```

``linearize(u, traced_params) -&gt; solve`` by one direct factorization per
linearization, kept across the path (cuDSS: analyzed once, re-factorized).
``&quot;auto&quot;`` resolves to a symmetric indefinite factorization.

#### arclength\_solver

```python
def arclength_solver(bc,
                     projection,
                     residual: Callable,
                     *,
                     tangent: Optional[Callable] = None,
                     linearize: Optional[Callable] = None,
                     solver_options=None,
                     preconditioner: Optional[Callable] = None,
                     options: Optional[ArcLengthOptions] = None,
                     problem=None) -> ArcLengthSolver
```

Arc-length continuation from a residual and a tangent (or linearization).

Parameters
----------
- **bc** (*DirichletBC*): The Dirichlet condition at load factor 1 (prescribed values ``lam * bc.bc_vals`` at load factor ``lam``).
- **projection** (*BCOO*): Prolongation ``P`` of the reduced unknowns.
- **residual** (*callable*): ``residual(u, traced_params)`` — full residual, no BCs applied. Pass a :class:`jax.tree_util.Partial` holding its arrays (e.g. ``SmoothedStrainProblem.residual_function()``) so they are arguments of the compiled residual rather than constants compiled into it.
- **tangent** (*callable, optional*): ``tangent(u, traced_params) -&gt; CSRMatrix`` of the reduced, BC-applied tangent ``PᵀK_bcP``, solved with ``solver_options``.
- **linearize** (*callable, optional*): ``linearize(u, traced_params) -&gt; solve(rhs)``; replaces ``tangent``.
- **solver_options** (*DirectSolverOptions or KrylovSolverOptions, optional*): For ``tangent``. Default: a direct symmetric indefinite factorization.
- **preconditioner** (*callable, optional*): For a Krylov solve: see :func:``3.
- **options** (*ArcLengthOptions, optional*)
- **problem** (*optional*): Kept on the solver for reference only.


Returns
-------
ArcLengthSolver
    As from :func:``4: ``init()``, then
    ``step(traced_params, state, ds)``.

