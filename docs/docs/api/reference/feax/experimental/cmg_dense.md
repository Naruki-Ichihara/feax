---
sidebar_label: cmg_dense
title: feax.experimental.cmg_dense
---

feax.experimental.cmg_dense — the narrow-band multigrid of :mod:`cmg` on dense
box arrays, without index arrays.
======================================================================

``NarrowBandCMG`` numbers the band compactly and reaches a cell&#x27;s nodes through
an index table (``edof``, 8 nodes per cell on every level, plus the transfer
tables). On a GPU those indirect reads dominate the cost of a matvec, and the
tables dominate the memory. ``DenseCMG`` keeps the same solver -- the same
operator, the same level hierarchy, the same transfers, the same Chebyshev
smoother -- but stores every field as a dense array over the bounding box:

- a nodal field is ``(nx+1, ny+1, nz+1, vec)``, a cell field ``(nx, ny, nz)``;
- the 8 corners of every cell are 8 shifted slices of the nodal array;
- restriction / prolongation are strided slices (trilinear, coarse node
  ``(I, J, K)`` = fine node ``(2I, 2J, 2K)``);
- the band is a boolean cell mask: cells outside it have no stiffness, nodes
  outside it are held (like Dirichlet nodes), so the linear system is the band
  system exactly.

Nothing depends on the shape of the band, so a moving band needs no rebuild and
no recompilation: ``solve(rho, mask, b)`` is one compiled program per grid.

The memory follows the box, not the band: it pays when the band fills a fair
share of the box (tens of percent), and loses for a thin shell in a large box,
where ``NarrowBandCMG`` / ``SlabCMG`` remain the tool.

Several devices: the box is cut into ``n_slabs`` equal slabs along x (cuts on
the coarsest grid lines); a slab holds its cells and the node planes on both
its faces, the shared plane on both sides (consistent values). The per-slab
program runs under ``jax.shard_map``; the only communication is one node plane
per face (``ppermute``) and the scalar reductions (``psum`` / ``pmax``).

Precision: float64. Smoother: Chebyshev (block-Jacobi scaled); the coarsest
level is solved by block-Jacobi PCG.

## DenseCMG Objects

```python
class DenseCMG()
```

Matrix-free geometric multigrid PCG on dense box arrays (see the module docstring).

``grid``       : the :class:`feax.StructuredGrid` (bounding box of the band).
``fixed_pred`` : ``(ni, nj, nk, nx, ny, nz) -&gt; bool`` over nodes (grid indices
                 and the cell dims of that level), as for ``NarrowBandCMG``;
                 ``(n,)`` or ``(n, vec)``.
``material``   : a :class:``5 (default:
                 isotropic SIMP elasticity from ``nu, Emin, E0, penal``).
``n_slabs``    : number of devices (default 1); ``devices``: which ones.
``pre, post``  : Chebyshev degrees; ``cheb_ratio``: interval ``[lam/ratio, lam]``.
``coarse_tol, coarse_maxit`` : block-Jacobi PCG on the coarsest level.

The box is padded with empty cells to a multiple of ``2**(L-1)`` cells per
axis (and of ``n_slabs`` slabs along x), so every level halves exactly.

#### split\_cells

```python
def split_cells(x)
```

Cell field ``(nx, ny, nz)`` -&gt; ``(P, W, Ny, Nz)`` (zero-padded).

#### merge\_cells

```python
def merge_cells(xs)
```

``(P, W, Ny, Nz)`` (one row per device) -&gt; ``(nx, ny, nz)`` on the first device.

#### split\_nodes

```python
def split_nodes(b)
```

Nodal field ``(nx+1, ny+1, nz+1, vec)`` -&gt; ``(P, W+1, Ny+1, Nz+1, vec)``;
a shared plane carries its full value in both slabs.

#### put

```python
def put(x)
```

Place a ``(P, ...)`` array on the devices, one row each.

#### create\_solver

```python
def create_solver()
```

``solve(rho_s, mask_s, b_s) -&gt; dict`` with ``u`` ``(P, W+1, Ny+1, Nz+1, vec)``,
``c`` (compliance), ``dc`` (its design sensitivity, shaped like ``rho_s``),
``iterations`` and ``residual``.

``rho_s``: design per slab (``split_cells``), ``mask_s``: the band as a
boolean cell mask (``split_cells``), ``b_s``: the load (``split_nodes``).
Nothing is rebuilt when the band changes: it is an argument.

