---
sidebar_label: continuation
title: feax.solvers.continuation
---

Arc-length continuation of a displacement-driven equilibrium path.

A nonlinear problem loaded through its Dirichlet values, ``u = lam * u_bar`` on
the constrained dofs, is usually solved in steps of the load factor ``lam``.
That fails where the path turns back in ``lam`` (a snap-back): past such a
point there is no equilibrium at a larger ``lam`` nearby, and Newton&#x27;s method
diverges. Arc-length continuation makes ``lam`` an unknown and prescribes the
length of the step along the path instead, so the path can be followed through
limit points in ``lam``.

The unknowns are the reduced dofs ``x`` of a projection ``P`` (``u = P x`` off
the Dirichlet rows; pass the identity-like ``P`` of
:func:``0 with no pairs for a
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

## ArcLengthOptions Objects

```python
@dataclass(frozen=True)
class ArcLengthOptions()
```

Controls of :func:`create_arclength_solver`.

Parameters
----------
- **tol** (*float, default 1e-6*): A step has converged when ``|R| &lt;= tol * |q| * max(|lam|, |dlam0|)``: the reduced residual against the reduced force that the current load (or, at the start, the predictor) puts on the free dofs.
- **atol** (*float, default 0.0*): Absolute alternative: converged when ``|R| &lt;= atol``.
- **max_iter** (*int, default 12*): Corrector iterations before the step is given up.
- **psi** (*float, optional*): Weight of ``lam`` in the arc length. ``None`` (default) takes ``|dx/dlam|`` of the first step, so that ``x`` and ``lam`` contribute equally there; ``0`` measures the displacements alone.
- **verbose** (*bool, default False*): Print the residual of every corrector iteration.


## ArcLengthState Objects

```python
class ArcLengthState(NamedTuple)
```

A point of the path and the step that led to it.

``u``: full dof vector. ``lam``: load factor. ``dx``, ``dlam``: the last
converged increment (reduced dofs, load factor), which gives the next
predictor its direction; ``None`` / ``0`` before the first step. ``psi``:
the arc-length weight in use. ``converged``, ``iterations``: of the step
that produced this state.

## ArcLengthSolver Objects

```python
class ArcLengthSolver()
```

Returned by :func:`create_arclength_solver`.

#### init

```python
def init(u=None, lam: float = 0.0) -> ArcLengthState
```

The starting point: ``u`` (default zero) at load factor ``lam``.

#### bc\_at

```python
def bc_at(lam)
```

The Dirichlet condition at load factor ``lam``.

#### residual

```python
def residual(traced_params, u, lam)
```

``(R, q)``: the reduced residual and its derivative ``dR/dlam`` at
``u`` (which carries ``lam`` times the unit values on the Dirichlet rows).

#### step

```python
def step(traced_params, state: ArcLengthState, ds: float) -> ArcLengthState
```

One arc-length step of length ``ds`` from ``state``.

Returns the new state; if its ``converged`` is False it is the last
iterate, not a point of the path: retry from ``state`` with a smaller
``ds``.

#### create\_arclength\_solver

```python
def create_arclength_solver(problem,
                            bc,
                            projection,
                            solver_options=None,
                            preconditioner=None,
                            options: Optional[ArcLengthOptions] = None,
                            traced_structure=None) -> ArcLengthSolver
```

Arc-length continuation for a problem loaded through its Dirichlet values.

Parameters
----------
- **problem** (*Problem*)
- **bc** (*DirichletBC*): The Dirichlet condition at load factor 1: at load factor ``lam`` the prescribed values are ``lam * bc.bc_vals`` (rows whose value is zero stay fixed).
- **projection** (*BCOO*): Prolongation ``P`` of the reduced solve (periodic node pairs, macroscopic strains, ...).
- **solver_options** (*DirectSolverOptions or KrylovSolverOptions, optional*): Linear solver of the reduced tangent. Default: ``DirectSolverOptions()``, resolved to a symmetric indefinite factorization (LDLT with cuDSS), since past a limit point the tangent is indefinite. For the same reason a Krylov solver should be ``gmres`` (``cg`` needs a positive definite operator), and an explicitly chosen direct solver must not be Cholesky.
- **preconditioner** (*optional*): As for ``create_solver(projection=...)``. An :class:``4 that rebuilds is rebuilt once per iteration and shared by its two solves.
- **options** (*ArcLengthOptions, optional*)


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
```python
>>> arc = fe.create_arclength_solver(problem, bc_unit, P, fe.DirectSolverOptions())
>>> state, ds = arc.init(), 0.01
>>> while state.lam < 1.0:
...     new = arc.step(tp, state, ds)
...     if new.converged:
...         state = new
...     else:
...         ds *= 0.5
```

