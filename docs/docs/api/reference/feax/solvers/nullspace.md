---
sidebar_label: nullspace
title: feax.solvers.nullspace
---

Constant null space of a scalar pure-Neumann problem.

With no Dirichlet condition, a scalar diffusion (Poisson) operator is singular:
adding a constant to the solution on one connected piece of the mesh changes
nothing. ``create_solver(..., nullspace=&quot;constant&quot;)`` removes that freedom in
two steps, both outside the linear solver, so every backend works unchanged:

1. **Pin.** One node per connected component is held at zero with an ordinary
   Dirichlet row. The pinned system is nonsingular, so a direct solver
   (cuDSS, CHOLMOD, UMFPACK), CG with any preconditioner, AMG, or Newton
   solves it, and its custom VJP gives exact gradients.
2. **Gauge.** The pinned solution is shifted, piece by piece, to zero
   weighted mean, ``u &lt;- u - (sum_i m_i u_i) / (sum_i m_i)`` with
   ``m_i = integral(phi_i)``, i.e. a zero physical mean ``integral(u) = 0``.
   The shift is linear, so gradients pass through it.

For a compatible load (``integral(f) + integral(g) = 0`` on each piece, the
solvability condition of the continuous problem) the pinned solution differs
from every other solution by a constant per piece, so the result is the exact
zero-mean solution, independent of which node was pinned. An incompatible load
has no solution; the pinned solve then returns one that absorbs the mismatch at
the pinned node, so check compatibility of the load you assemble.

The approach and the mass-weighted gauge follow the proposal of gd193
(feax PR ``0).

#### component\_labels

```python
def component_labels(cells, num_nodes: int) -> onp.ndarray
```

Label each node with the connected component of the mesh it is in.

Two nodes are connected when they share a cell. Nodes in no cell get a
component of their own. Returns dense labels ``0..K-1`` in order of first
appearance by node index.

#### nodal\_weights

```python
def nodal_weights(fe)
```

``m_i = integral(phi_i)`` on the mesh, from the shape-function table
and the physical quadrature weights (any element order).

#### check\_constant\_nullspace

```python
def check_constant_nullspace(problem, bc, projection) -> None
```

The construction-time contract of ``nullspace=&quot;constant&quot;``.

## ConstantNullspace Objects

```python
class ConstantNullspace()
```

Pinned Dirichlet rows and the zero-mean gauge of a scalar mesh.

``bc`` pins the lowest-numbered node of each connected component to zero;
``gauge(u)`` shifts each component of ``u`` (last axis: the flat dofs) to
zero weighted mean. ``gauge`` is a linear projection (``gauge(gauge(u)) ==
gauge(u)``), jit/vmap/grad-safe.

#### mean

```python
def mean(u)
```

Weighted mean of each component, shape ``(..., K)``.

#### gauge

```python
def gauge(u)
```

``u`` shifted to zero weighted mean on every component.

