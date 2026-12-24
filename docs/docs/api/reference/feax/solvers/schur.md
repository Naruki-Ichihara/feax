---
sidebar_label: schur
title: feax.solvers.schur
---

A reduced operator split into its nodal block and a few global unknowns.

A prolongation with global columns (the macroscopic strains of
:func:`feax.flat.pbc.prolongation_matrix_from_node_pairs`) couples each such
unknown to every node: ``PᵀJP`` gets a handful of dense rows and columns. An
AMG hierarchy built on that operator aggregates through them and coarsens
badly (on a 123k-unknown periodic fiber cell: operator complexity 4.2 and 260
GMRES iterations, against 1.6 and 60 for the nodal block alone).

:class:`BlockSplit` orders the unknowns as nodal ``p`` and global ``g`` and
solves ``K x = r`` by block elimination,

    Kpp Z = Kpg,   S = Kgg - Kgp Z,
    Kpp y = r_p,   x_g = S⁻¹ (r_g - Kgp y),   x_p = y - Z x_g,

so the AMG hierarchy (and the Krylov iterations it preconditions) only ever
sees the sparse nodal block. ``Z`` costs one solve per global unknown and is
shared by every right-hand side of the same operator.

#### GLOBAL\_COLUMN\_MIN\_NNZ

A column of the prolongation with more entries than this is a global unknown.
A nodal column carries one entry per periodic image of its node: at most 8
(a corner of a cell periodic in x, y and z). A macroscopic strain column has
one entry per slave node.

#### pattern\_key

```python
def pattern_key(indptr, indices)
```

A fingerprint of a CSR pattern (shape, nnz and a hash of both index
arrays), to tell the patterns of different matrices apart on the host.

#### global\_columns

```python
def global_columns(P, min_nnz: int = GLOBAL_COLUMN_MIN_NNZ)
```

Indices of the columns of the BCOO prolongation ``P`` that are global
unknowns (more than ``min_nnz`` entries), as a sorted numpy array.

## BlockSplit Objects

```python
@jax.tree_util.register_pytree_node_class
class BlockSplit()
```

Static index maps splitting a CSR pattern into the ``p``/``g`` blocks.

Built on the host from the pattern of the reduced operator; :meth:`split`
gathers the blocks from the values and is traceable. A pytree whose leaves
are the (device) index maps, so a jitted function that receives it — or an
:class:`~feax.solvers.preconditioners.AMGPreconditioner` carrying it — as an
argument does not compile the nnz-sized maps in as constants.

#### split

```python
def split(K)
```

``(Kpp, Kpg, Kgp, Kgg)``: ``Kpp`` a CSRMatrix, the others dense.

#### nodal

```python
def nodal(K)
```

The nodal block ``Kpp`` alone.

#### restrict\_rows

```python
def restrict_rows(B)
```

Rows of a near-null-space (or any ``(n, k)`` array) on the nodal unknowns.

#### factor

```python
def factor(K, solve_pp)
```

Block elimination of ``K`` with ``solve_pp(rhs) ≈ Kpp⁻¹ rhs``.

Returns ``(Z, S_inv, Kgp)``, the state :meth:`solve` needs; computing
it costs ``n_g`` nodal solves. Traceable.

#### solve

```python
def solve(state, solve_pp, r)
```

``K⁻¹ r`` from the :meth:`factor` state: one nodal solve. Traceable.

#### amg\_schur\_solver

```python
def amg_schur_solver(krylov, krylov_kwargs)
```

Compiled ``(factor, solve)`` for a reduced operator whose AMG
preconditioner carries a :class:`BlockSplit`.

``state = factor(K, pre)`` runs the ``n_g`` nodal solves of the
elimination; ``solve(K, pre, state, rhs)`` is then one nodal solve per
right-hand side. The nodal solves are ``krylov`` (a
``jax.scipy.sparse.linalg`` solver) on ``Kpp`` preconditioned by one cycle
of ``pre``. ``pre`` is an argument: a rebuilt hierarchy with the same level
sizes reuses the compiled functions.

