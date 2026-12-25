"""Constant null space of a scalar pure-Neumann problem.

With no Dirichlet condition, a scalar diffusion (Poisson) operator is singular:
adding a constant to the solution on one connected piece of the mesh changes
nothing. ``create_solver(..., nullspace="constant")`` removes that freedom in
two steps, both outside the linear solver, so every backend works unchanged:

1. **Pin.** One node per connected component is held at zero with an ordinary
   Dirichlet row. The pinned system is nonsingular, so a direct solver
   (cuDSS, CHOLMOD, UMFPACK), CG with any preconditioner, AMG, or Newton
   solves it, and its custom VJP gives exact gradients.
2. **Gauge.** The pinned solution is shifted, piece by piece, to zero
   weighted mean, ``u <- u - (sum_i m_i u_i) / (sum_i m_i)`` with
   ``m_i = integral(phi_i)``, i.e. a zero physical mean ``integral(u) = 0``.
   The shift is linear, so gradients pass through it.

For a compatible load (``integral(f) + integral(g) = 0`` on each piece, the
solvability condition of the continuous problem) the pinned solution differs
from every other solution by a constant per piece, so the result is the exact
zero-mean solution, independent of which node was pinned. An incompatible load
has no solution; the pinned solve then returns one that absorbs the mismatch at
the pinned node, so check compatibility of the load you assemble.

The approach and the mass-weighted gauge follow the proposal of gd193
(feax PR #21).
"""

from __future__ import annotations

import numpy as onp
import jax.numpy as jnp

from ..DCboundary import DirichletBC


def component_labels(cells, num_nodes: int) -> onp.ndarray:
    """Label each node with the connected component of the mesh it is in.

    Two nodes are connected when they share a cell. Nodes in no cell get a
    component of their own. Returns dense labels ``0..K-1`` in order of first
    appearance by node index.
    """
    cells = onp.asarray(cells, dtype=onp.int64)
    parent = onp.arange(num_nodes, dtype=onp.int64)

    def find(x):
        root = x
        while parent[root] != root:
            root = parent[root]
        while parent[x] != root:  # path compression
            parent[x], x = root, parent[x]
        return root

    # vectorized edges: every node of a cell joins the cell's first node
    if cells.size:
        first = onp.repeat(cells[:, 0], cells.shape[1] - 1)
        rest = cells[:, 1:].ravel()
        for a, b in zip(first.tolist(), rest.tolist()):
            ra, rb = find(a), find(b)
            if ra != rb:
                if ra < rb:
                    parent[rb] = ra
                else:
                    parent[ra] = rb
    roots = onp.fromiter((find(i) for i in range(num_nodes)), dtype=onp.int64, count=num_nodes)
    _, labels = onp.unique(roots, return_inverse=True)
    return labels.astype(onp.int32)


def nodal_weights(fe):
    """``m_i = integral(phi_i)`` on the mesh, from the shape-function table
    and the physical quadrature weights (any element order)."""
    local = onp.einsum("qn,cq->cn", onp.asarray(fe.shape_vals), onp.asarray(fe.JxW))
    m = onp.zeros(int(fe.num_total_nodes), dtype=local.dtype)
    onp.add.at(m, onp.asarray(fe.cells), local)
    return m


def check_constant_nullspace(problem, bc, projection) -> None:
    """The construction-time contract of ``nullspace="constant"``."""
    if len(problem.fes) != 1 or int(problem.vec[0]) != 1:
        raise ValueError(
            "nullspace='constant' needs a single scalar field (vec=1): the null "
            "space of a vector or mixed problem is not the constants per piece "
            "(elasticity has rigid-body modes).")
    if bc is not None and len(onp.asarray(bc.bc_rows)) != 0:
        raise ValueError(
            "nullspace='constant' is for a pure-Neumann problem: the Dirichlet "
            "condition already fixes the constant. Pass an empty DirichletBC "
            "(feax.DirichletBCConfig([]).create_bc(problem)).")
    if projection is not None:
        raise ValueError("nullspace='constant' cannot be combined with projection=.")


class ConstantNullspace:
    """Pinned Dirichlet rows and the zero-mean gauge of a scalar mesh.

    ``bc`` pins the lowest-numbered node of each connected component to zero;
    ``gauge(u)`` shifts each component of ``u`` (last axis: the flat dofs) to
    zero weighted mean. ``gauge`` is a linear projection (``gauge(gauge(u)) ==
    gauge(u)``), jit/vmap/grad-safe.
    """

    def __init__(self, problem):
        fe = problem.fes[0]
        n = int(fe.num_total_nodes)
        labels = component_labels(fe.cells, n)
        self.num_components = int(labels.max()) + 1 if n else 0
        # lowest node index in each component
        pins = onp.full(self.num_components, n, dtype=onp.int64)
        onp.minimum.at(pins, labels, onp.arange(n))
        self.pinned_nodes = pins.astype(onp.int32)

        m = nodal_weights(fe)
        mass = onp.zeros(self.num_components, dtype=m.dtype)
        onp.add.at(mass, labels, m)
        # a node in no cell has zero mass: it stays pinned at 0, untouched
        safe = onp.where(mass > 0, mass, 1.0)
        self._labels = jnp.asarray(labels)
        self._w = jnp.asarray(m)
        self._inv_mass = jnp.asarray(onp.where(mass > 0, 1.0 / safe, 0.0))

        mask = onp.zeros(n, dtype=bool)
        mask[self.pinned_nodes] = True
        self.bc = DirichletBC(
            bc_rows=jnp.asarray(self.pinned_nodes),
            bc_mask=jnp.asarray(mask),
            bc_vals=jnp.zeros(self.num_components, dtype=jnp.asarray(m).dtype),
            total_dofs=n,
        )

    def mean(self, u):
        """Weighted mean of each component, shape ``(..., K)``."""
        u = jnp.asarray(u)
        sums = jnp.zeros(u.shape[:-1] + (self.num_components,), dtype=u.dtype)
        sums = sums.at[..., self._labels].add(u * self._w.astype(u.dtype))
        return sums * self._inv_mass.astype(u.dtype)

    def gauge(self, u):
        """``u`` shifted to zero weighted mean on every component."""
        u = jnp.asarray(u)
        return u - jnp.take(self.mean(u), self._labels, axis=-1)
