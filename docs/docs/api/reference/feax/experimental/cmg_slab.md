---
sidebar_label: cmg_slab
title: feax.experimental.cmg_slab
---

Slab-decomposed cmg: the narrow-band MGPCG split over several devices — experimental.

:class:`SlabCMG` runs the matrix-free geometric-multigrid PCG of
:class:`feax.experimental.NarrowBandCMG` with the band cut into ``n_slabs``
slabs along x, one slab per device, inside one process (``jax.shard_map``).
Memory per device is O(band / n_slabs); the devices exchange only the nodes on
the cut planes.

How it is cut
-------------
* The cuts are cell-index planes ``x = c_s`` chosen so that every slab holds
  about the same number of band cells, and every ``c_s`` is a multiple of
  ``2**(L-1)`` (``L`` = multigrid levels). A fine cell and its coarse parent
  are then always in the same slab, on every level, so material coarsening and
  prolongation need no communication.
* A node on a cut plane that both neighbouring slabs touch is held by both.
  Vectors are kept *consistent*: both copies hold the full value. A slab
  assembles the partial sum over its own cells, and one neighbour exchange
  (``ppermute``) adds the other slab&#x27;s part. Inner products count a shared
  node once (it is owned by the lower slab).
* The 8-colour block Gauss-Seidel smoother does that exchange once per colour,
  restriction once per level; the iteration is the single-device one up to the
  order of floating-point sums.
* The coarsest level is solved by a block-Jacobi PCG that is itself
  distributed (no gather, no cuDSS): the counterpart of the single-device
  ``KrylovSolverOptions`` coarse solve.

Scope of this first version: forward solve plus the self-adjoint compliance
and its design sensitivity, float64 throughout (``precision=&quot;mixed&quot;`` of the
wrapped solver is ignored), any :class:``0. Not yet: the implicit-diff
vjp wrapper for other objectives. A moving band reuses the compiled solve
while its padded per-slab sizes stay in the same ``bucket``.

Usage::

    cmg  = NarrowBandCMG(grid, fixed_pred)
    slab = SlabCMG(cmg, n_slabs=8)                 # devices: jax.devices()[:8]
    part = slab.build(active_cells)
    b    = cmg.load_vector(part[&quot;levels&quot;], node_ids)
    solve = slab.create_solver(part)
    out = solve(slab.split_cells(part, rho_band), slab.split_nodes(part, b))
    u  = slab.merge_nodes(part, out[&quot;u&quot;])          # band DOF layout of NarrowBandCMG
    dc = slab.merge_cells(part, out[&quot;dc&quot;])         # d(compliance)/d(design), band cells
    out[&quot;c&quot;], out[&quot;iterations&quot;], out[&quot;residual&quot;]

    c = slab.compliance(part, b)                   # rho_band -&gt; compliance, a JAX function
    jax.grad(c)(rho_band)                          # the adjoint sensitivity, through jax.grad

On one machine without several GPUs, emulate the devices on the CPU::

    JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=8 python ...

#### slab\_cuts

```python
def slab_cuts(cells_x, nx, n_slabs, align, weights=None)
```

Cut planes ``c_0 = 0 &lt; c_1 &lt; ... &lt; c_P = nx`` (cell indices along x).

The interior cuts are multiples of ``align`` and split the band cells
(``cells_x``: the x index of every band cell) as evenly as that allows --
or in the proportions ``weights`` (one per slab), e.g. a smaller share for
a device that also holds other data; every slab is at least ``align``
cells thick.

## SlabCMG Objects

```python
class SlabCMG()
```

``NarrowBandCMG`` over ``n_slabs`` devices (see the module docstring).

``cmg``     : the single-device solver; its material, Dirichlet predicate,
              level count, smoothing sweeps and CG tolerance are reused.
``n_slabs`` : number of slabs = number of devices used.
``devices`` : the devices (default: the first ``n_slabs`` of
              ``jax.devices()``).
``coarse_tol``, ``coarse_maxit`` : the distributed coarsest-level PCG.

#### build

```python
def build(active_cells, cuts=None)
```

Partition the band of ``active_cells`` into slabs.

Returns ``part``: ``levels`` (the single-device band structure, for
loads and for comparing), ``cuts``, the per-slab arrays ``S`` (one dict
per level, every array stacked over the slabs and padded to a common
capacity) and the slab &lt;-&gt; band index maps.

#### split\_cells

```python
def split_cells(part, x)
```

Band cell array ``(na, ...)`` -&gt; ``(P, CE, ...)`` (zero-padded).

#### put

```python
def put(x)
```

Place a ``(P, ...)`` array on the devices, one row each (a no-op for an
array that is already there). A host array goes row by row straight to its
device, never whole through the first one.

#### split\_cells\_dev

```python
def split_cells_dev(part, x)
```

``split_cells`` for a device array (band ``(na,)`` -&gt; ``(P, CE)``), without
a round trip through the host.

#### merge\_cells\_dev

```python
def merge_cells_dev(part, xs)
```

``merge_cells`` on the device: ``(P, CE)`` (one row per device) -&gt; band
``(na,)`` on the first device.

#### split\_nodes

```python
def split_nodes(part, b)
```

Band DOF vector ``(nnode*vec,)`` -&gt; ``(P, CN*vec)``, consistent
(a shared node carries its full value in both slabs).

#### create\_solver

```python
def create_solver(part)
```

``solve(params_s, b_s) -&gt; dict`` with ``u`` ``(P, CN*vec)`` (one row
per device; ``merge_nodes`` gives the band layout), ``c`` (compliance
``b^T u``), ``dc`` (its design sensitivity per slab cell, shaped like
``params_s``; ``merge_cells``), ``iterations`` and ``residual``.

``params_s``: the design per slab (``split_cells``; an array or a
tuple of arrays), ``b_s``: the load per slab (``split_nodes``). The
structure is placed on the devices once here.

#### compliance

```python
def compliance(part, b)
```

The compliance ``b^T u(rho)`` as a JAX function of the band design ``rho``
(``(na,)``, the cells of ``part``), solved over the devices. Its gradient is the
adjoint sensitivity the solve already returns (compliance is self-adjoint), wired
in with ``jax.custom_vjp``, so ``jax.grad`` and ``jax.value_and_grad`` work and
compose with the rest of a JAX program; no second solve.

``b``: the load in the band DOF layout (``cmg.load_vector`` /
``cmg.face_load_vector``).

