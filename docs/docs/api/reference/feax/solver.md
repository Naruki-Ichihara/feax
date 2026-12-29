---
sidebar_label: solver
title: feax.solver
---

Nonlinear and linear solvers for FEAX finite element framework.

This module provides Newton-Raphson solvers and solver configuration
utilities for solving finite element problems. It includes both JAX-based
solvers for performance and Python-based solvers for debugging.

Key Features:
- Newton-Raphson solvers with line search and convergence control
- Multiple solver variants: while loop, fixed iterations, and Python debugging
- Solver configuration via AbstractSolverOptions hierarchy
  (DirectSolverOptions, KrylovSolverOptions, or legacy SolverOptions)
- Support for multipoint constraints via prolongation matrices

Linear/backward/newton/reduced implementations live under ``solvers/``.

## Solver Objects

```python
class Solver()
```

The callable :func:`create_solver` returns.

Calling it runs the solve, ``solver(traced_params, initial_guess=None,
bc=None, traced_structure=None, preconditioner=None)``, and (by default)
wraps the result in a :class:`feax.Solution`. It also carries what it was
built from — ``problem``, ``bc``, ``options``, ``adjoint_options``,
``sample_params``, ``traced_structure``, ``preconditioner``, ``linear``,
``symmetric_elimination``, ``projection`` — and can assemble its own
operator (:meth:``4) and residual (:meth:``5); this is what
:func:``6 uses to batch it.

#### residual

```python
def residual(sol, traced_params, bc=None, traced_structure=None)
```

The BC-applied residual ``r(sol; traced_params)`` (flat).

#### assemble

```python
def assemble(sol, traced_params, bc=None, traced_structure=None)
```

The BC-applied tangent at ``sol`` as a :class:`feax.csr.CSRMatrix`.

#### create\_solver

```python
def create_solver(
        problem: Problem,
        bc: DirichletBC,
        solver_options: Optional[AbstractSolverOptions] = None,
        adjoint_solver_options: Optional[AbstractSolverOptions] = None,
        newton_options: Optional[NewtonOptions] = None,
        linear: bool = False,
        projection: Optional[BCOO] = None,
        traced_params=None,
        extra_residual_fn: Optional[Callable] = None,
        symmetric_elimination: bool = True,
        traced_structure=None,
        return_solution: bool = True,
        preconditioner=None,
        adjoint_preconditioner=None,
        nullspace: Optional[str] = None,
        extra_state=None) -> Callable
```

Create a differentiable solver with custom VJP for gradient computation.

Parameters
----------
- **problem** (*Problem*): The feax Problem instance.
- **bc** (*DirichletBC*): Boundary conditions.
- **solver_options** (*AbstractSolverOptions, optional*): Options for the forward linear solve. Accepts any subclass of ``AbstractSolverOptions``:
- **adjoint_solver_options** (*AbstractSolverOptions, optional*): Options for the adjoint solve in the backward pass. Defaults to same as ``solver_options``.
- **newton_options** (*NewtonOptions, optional*): Newton-specific nonlinear controls (tolerances and line search). Only used for the nonlinear path (``linear=False``).
- **linear** (*bool, default False*): Selects the solve path:
- **projection** (*BCOO matrix, optional*): Prolongation (projection) matrix of a reduced solve, e.g. periodic boundary conditions: the system is solved for the reduced DOFs of ``PᵀJP``. A reduced solver does one linear solve at the initial guess, whatever ``linear`` is, unless ``newton_options`` is given: then it iterates Newton steps in the reduced space to convergence (pass ``linear=False``, the default).
- **traced_params** (*TracedParams, optional*): Sample internal variables for auto solver selection and cuDSS pre-warming. Required when ``solver=&quot;auto&quot;`` or cuDSS is used.
- **extra_residual_fn** (*callable, optional*): Additional residual contribution: ``extra_residual_fn(sol_flat) -&gt; residual_flat``. Requires the nonlinear path (``linear=False``). Two treatments:
- **extra_state** (*pytree, optional*): A sample state of ``extra_residual_fn`` — history it depends on but does not solve for, e.g. the damage of a cohesive law. Give it, and each solve takes the current state as ``solver(traced_params, u0, extra_state=s)``: a runtime argument of the compiled kernels, so updating it between load steps takes effect (a value read from a closure would be baked into the first compilation). A call without it uses the sample. The state is not differentiated; it must keep the sample&#x27;s shapes.
- **symmetric_elimination** (*bool, default True*): Controls how Dirichlet BCs are applied to the Jacobian matrix.
- **traced_structure** (*TracedStructure, optional*): A :class:``6 for this problem. When given, every sample assembly done at solver-construction time is routed through the TracedStructure path instead of the no-TracedStructure path, namely:
- **return_solution** (*bool, default True*): The solver returns a :class:``03 (the default): ``sol.field(i)`` replaces ``problem.unflatten_fn_sol_list(sol)[i]``, ``sol.node_var(component=)`` bridges into the next solve&#x27;s ``TracedParams`` (or pass the Solution directly as a volume var), and array/arithmetic protocols keep it usable wherever a flat vector is expected (``jnp.dot``, ``sol - ref``, ``band.scatter_sol``, or as the next call&#x27;s ``initial_guess``). Pass ``False`` for the raw flat DOF vector.
- **preconditioner** (*callable, optional*): The preconditioner of a Krylov forward solve, as one callable ``preconditioner(op) -&gt; M`` that is called inside each solve with that solve&#x27;s operator (a :class:``24: matvec, and the assembled values / diagonal on demand) and returns ``M(r) -&gt; z``. Built-ins: :func:``27 (diagonal of the current operator) and :func:``28 (a smoothed-aggregation hierarchy built from a sample operator); a fixed ``M`` is ``lambda op: M``. An error with a direct solver. It can be overridden per call, ``solver(tp, u0, preconditioner=P)``, which is how a pytree preconditioner (:class:``35) becomes a traced argument of a jitted solve instead of a closure constant. With the Newton solver, an AMG preconditioner whose ``rebuild_every`` is not 0 runs a host loop that rebuilds the hierarchy from the current tangent.
- **adjoint_preconditioner** (*callable, optional*): The same for the adjoint (backward-pass) solve. Defaults to ``preconditioner`` when the adjoint solve is Krylov.
- **nullspace** (*{`None, &quot;constant&quot;`}, optional*): ``&quot;constant&quot;`` solves a scalar pure-Neumann problem (no Dirichlet condition; ``bc`` must be empty), whose solution is defined only up to a constant on each connected piece of the mesh. One node per piece is pinned to zero, so every solver backend applies, and the result is shifted to zero mean, ``integral(u) = 0``, on each piece. Exact for a compatible load (``integral(f) + integral(g) = 0`` per piece); differentiable, and works with ``jax.jit`` / ``jax.vmap`` / :func:``52. The call-time ``bc=`` override is not accepted. See :mod:``55.


Returns
-------
callable
    When ``DirectSolverOptions`` is used:
        ``solver(traced_params, initial_guess=None, bc=None, traced_structure=None) -&gt; solution``
        (``initial_guess`` is optional and ignored if provided.)
    When ``KrylovSolverOptions`` is used:
        ``solver(traced_params, initial_guess, bc=None, traced_structure=None) -&gt; solution``

    The optional ``bc`` parameter accepts a
    :class:``68 whose ``bc_rows`` match the
    original BC but ``bc_vals`` may differ.  This avoids rebuilding
    the solver when only prescribed values change (e.g. incremental
    loading).  Use :meth:``73 for convenience.

    Pass ``traced_structure=ts`` to run the solve on the TracedStructure
    path (required if the host slot maps were released — the default of
    ``TracedStructure.from_problem``); omit it to use the
    no-TracedStructure path.

Examples
--------
```python
>>> # Direct solver (auto-selects cuDSS on GPU, spsolve on CPU)
>>> solver = create_solver(problem, bc, solver_options=DirectSolverOptions(),
...                        linear=True, traced_params=traced_params)
>>> solution = solver(traced_params)
>>>
>>> # Iterative solver with auto selection
>>> solver = create_solver(problem, bc, solver_options=KrylovSolverOptions(),
...                        linear=True, traced_params=traced_params)
>>> solution = solver(traced_params, initial_guess)
>>>
>>> # Explicit solver selection (no traced_params needed for non-cuDSS)
>>> solver = create_solver(problem, bc, solver_options=KrylovSolverOptions(solver=&quot;gmres&quot;),
...                        linear=True)
>>> solution = solver(traced_params, initial_guess)
>>>
>>> # Incremental loading with non-symmetric BC elimination
>>> solver = create_solver(problem, bc,
...                        solver_options=DirectSolverOptions(solver=&quot;spsolve&quot;),
...                        newton_options=NewtonOptions(tol=1e-6, max_iter=20),
...                        symmetric_elimination=False,
...                        traced_params=traced_params)
>>> sol = zero_like_initial_guess(problem, bc)
>>> for step in range(1, num_steps + 1):
...     bc_step = bc.replace_vals(new_vals)  # update prescribed values
...     sol = solver(traced_params, sol, bc=bc_step)
```

