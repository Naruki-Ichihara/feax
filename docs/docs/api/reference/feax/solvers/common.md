---
sidebar_label: common
title: feax.solvers.common
---

Shared solver helpers.

Small stateless utilities used across linear/newton/reduced solver modules.

#### create\_x0

```python
def create_x0(bc_rows=None, bc_vals=None, P_mat=None)
```

Create BC-aware initial guess function for linear increments.

#### create\_x0\_parametric

```python
def create_x0_parametric(P_mat=None)
```

Create BC-aware initial guess function that takes bc as an explicit argument.

Unlike :func:`create_x0` which captures ``bc_rows``/``bc_vals`` in a closure,
this version accepts a :class:`DirichletBC` so it can be traced under ``jax.vmap``.

#### create\_direct\_solve\_fn

```python
def create_direct_solve_fn(options: DirectSolverOptions,
                           *,
                           cache_namespace: str = "global")
```

Create a direct linear solve function.

#### create\_direct\_factorizer

```python
def create_direct_factorizer(options: DirectSolverOptions)
```

Host-side factorization that is kept and reused across calls.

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

#### create\_direct\_preconditioner

```python
def create_direct_preconditioner(options: DirectSolverOptions)
```

``factor(A) -&gt; M``: a direct factorization of ``A`` as a preconditioner
that can be called inside ``jax.jit``.

``M(b) ≈ A⁻¹ b`` is a pytree (a :class:`jax.tree_util.Partial` over the
cuDSS factor token, or over ``A`` for the host backends), so it can be an
*argument* of a jitted Krylov solve: GMRES on an exact operator,
preconditioned by the factorization of a nearby matrix (an element-wise
tangent, the tangent of an earlier iterate), runs as one compiled loop,
and a new factorization does not recompile it. ``factor`` itself runs
eagerly; as in :func:``3, cuDSS keeps one entry
and re-factorizes it while the pattern size is unchanged. With
``CUDSSOptions(factor_precision=&quot;float32&quot;)`` the factorization is fp32 and
``M`` applies it once, without the fp64 refinement of the direct solve.

Examples
--------
```python
>>> factor = create_direct_preconditioner(resolve_direct_solver(
...     DirectSolverOptions(), MatrixProperty.SYMMETRIC, MatrixView.FULL))
>>> @jax.jit
... def solve(K, M, b):
...     return jax.scipy.sparse.linalg.gmres(lambda v: K @ v, b, M=M)[0]
>>> x = solve(K, factor(K_element), b)
```

#### create\_iterative\_solve\_fn

```python
def create_iterative_solve_fn(options: KrylovSolverOptions,
                              preconditioner=None)
```

Create an iterative linear solve function ``solve(A, b, x0, preconditioner=None)``.

``A`` may be an assembled ``CSRMatrix``, a matvec callable, or a
:class:`feax.solvers.preconditioners.LinearOperator`. The preconditioner
(the one bound here, or the per-call override) is called with the
operator of the solve, ``preconditioner(op) -&gt; M``, so it is rebuilt from
the current operator every time.

#### create\_linear\_solve\_fn

```python
def create_linear_solve_fn(solver_options,
                           *,
                           preconditioner=None,
                           cache_namespace: str = "global")
```

Create a linear solve function ``solve(A, b, x0, preconditioner=None)``.

``preconditioner`` (``preconditioner(op) -&gt; M``) is bound as the default of
a Krylov solve; direct solves have none (passing one is an error).

#### prewarm\_direct\_solvers

```python
def prewarm_direct_solvers(problem,
                           bc,
                           traced_params,
                           J_bc_func,
                           forward_options,
                           adjoint_options,
                           forward_solve_fn,
                           adjoint_solve_fn,
                           traced_structure=None,
                           J_bc_func_parametric=None)
```

Pre-warm direct solve closures with concrete CSR structure.

This must run outside JAX tracing so the first-call direct initialization
does not capture tracers in closure state.

When ``traced_structure`` is given, the sample Jacobian is assembled on the
TracedStructure path (``J_bc_func_parametric``) so it never touches the
no-TracedStructure host slot maps — which may already have been released by
``TracedStructure.from_problem(free_scratch=True)``. Falls back to the
closure ``J_bc_func`` (no-TracedStructure path) otherwise.

#### check\_convergence

```python
def check_convergence(A, x, b, solver_options, matrix_view: MatrixView,
                      solver_label: str)
```

Check relative residual and return NaN solution when convergence fails.

