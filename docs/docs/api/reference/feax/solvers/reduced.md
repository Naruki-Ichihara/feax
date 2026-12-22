---
sidebar_label: reduced
title: feax.solvers.reduced
---

Reduced solver path for periodic constraints.

This module contains the P-matrix reduced solve path used by
``feax.solver.create_solver`` when ``P is not None``.

Two operator representations:

* **matrix-free** (``KrylovSolverOptions``): the reduced operator ``PᵀJP`` is
  applied as three matvecs ``Pᵀ(J(P v))`` — never assembled.
* **assembled** (``DirectSolverOptions`` / an AMG preconditioner that rebuilds): the reduced
  pattern is computed by a boolean triple product of the known ``P`` and
  connectivity patterns (:func:``4), and the
  operator is materialized from its matrix-free action by colored probing
  (:func:``5) — enabling direct factorization and
  AMG preconditioning for periodic problems.

#### create\_reduced\_solver

```python
def create_reduced_solver(problem,
                          bc,
                          projection,
                          solver_options,
                          adjoint_solver_options,
                          preconditioner=None,
                          adjoint_preconditioner=None,
                          newton_options=None)
```

Create the reduced solver for periodic boundary conditions.

One call solves the system linearized at the initial guess,
``u = u0 + P x`` with ``(PᵀJP) x = -Pᵀr`` — the solution of a linear
problem, and one Newton step of a nonlinear one. With ``newton_options``
the step is repeated to convergence (backtracking on the reduced residual
``|Pᵀr|``), starting from the initial guess with the Dirichlet values
imposed; the gradient is the adjoint at the converged state either way.

``KrylovSolverOptions`` runs fully matrix-free (three matvecs per Krylov
iteration); a ``preconditioner(op) -&gt; M`` sees the reduced operator (its
values assembled on demand by colored probing). ``DirectSolverOptions``,
and an :class:``4 that
rebuilds its hierarchy, assemble the reduced operator ``PᵀJP``: its
sparsity is the boolean triple product of the known patterns, its values
come from colored probes of the matrix-free action (``num_colors`` matvecs,
once per solve) — see :mod:``9. Periodic operators are symmetric
after symmetric elimination, so the adjoint reuses the same (assembled or
matrix-free) operator.

