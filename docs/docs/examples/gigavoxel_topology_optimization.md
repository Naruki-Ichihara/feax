# Giga-voxel topology optimization

The model on the front page is the GE jet engine bracket, optimized on a grid of
$1536 \times 1024 \times 640 \approx 1.0\times10^9$ voxels of 0.12 mm, on one machine with
four GPUs. This page explains how a billion-voxel design fits there, and what the picture
shows.

## The problem

- **Geometry.** The 2013 GrabCAD "GE jet engine bracket challenge" part. The STEP is the one
  pre-processed for the fenics-dolfiny demo: rotated onto the axes, the four bolt regions split
  off as separate volumes, and the bolt seats and pin bores marked.
- **Material.** Ti-6Al-4V, $E = 110$ GPa, $\nu = 0.31$.
- **Load case 3 of the challenge.** 9 500 lb on the pin bores at 42° from vertical. The bolt
  seats are clamped. The bolt volumes and a 2 mm shell around the pin bores are always solid.
- **Objective.** Minimum compliance with 10% of the part's volume and a sensitivity filter of
  radius 1.5 mm, clipped to between 1.5 and 3 cells on each level (3 cells, 0.36 mm, on the
  finest grid). The design is updated by optimality criteria (OC) with the global volume constraint.

## Why it fits: solve only where the material is

A dense design would store, mesh and solve all $10^9$ cells, about $3\times10^9$
unknowns. Three choices keep the work proportional to the structure instead:

1. **An implicit grid.** `StructuredGrid` computes connectivity and coordinates by index
   arithmetic, so the background domain costs nothing to store. The design variables are the
   268 M cells inside the part; the density and sensitivity are kept as float32 arrays over
   the whole grid on the first GPU.
2. **A narrow band.** Each iteration solves only the cells that carry material, plus a margin,
   and treats the rest as void. At the end that was 30.0 M cells of the 268 M in the part. The
   band moves with the design: it is extracted again every iteration.
3. **Matrix-free multigrid.** `NarrowBandCMG` is a geometric multigrid preconditioned CG that
   applies the HEX8 stiffness on the fly, so no matrix is assembled. Its memory is
   proportional to the band.

The [narrow-band tutorial](../advanced/narrowband_topology_optimization.md) covers these
three in detail on smaller grids.

## Four GPUs, one process: slabs

At the finest level even the band is too large for one GPU, so `SlabCMG` cuts it into four
slabs along $x$, one per GPU, inside one process (`jax.shard_map`):

- The cuts are cell planes chosen so that each slab holds its share of the band cells. Each cut
  is a multiple of $2^{L-1}$, so a fine cell and its coarse parents stay in the same slab on
  every multigrid level, and coarsening needs no communication.
- A node on a cut belongs to both neighboring slabs. Each slab sums over its own cells, and
  one neighbor exchange (`ppermute`) adds the other side's part. Only the cut planes travel
  between GPUs.
- The coarsest level is solved by a block-Jacobi preconditioned CG that is itself
  distributed. There is no gather and no direct solver.
- The compliance and its sensitivity come out of the same solve, since compliance is
  self-adjoint. `SlabCMG.compliance` wraps this as a JAX function, so `jax.grad` gives the
  design sensitivity through the slabs.

This run gave the first GPU 15% of the share of each of the others, because the first GPU
also holds the design arrays of the whole grid. Smoothing was Chebyshev of degree 3.

## Coarse to fine

The run starts at 1.92 mm and halves the cell size four times. Each level starts from the
previous level's design:

| level | cell | grid | cells in the part | iterations | band at the end | time |
|---:|---:|---|---:|---:|---:|---:|
| 4 | 1.92 mm | 96 × 64 × 40 | 66 391 | 60 | 16 k | 170 s |
| 3 | 0.96 mm | 192 × 128 × 80 | 518 k | 30 | 91 k | 110 s |
| 2 | 0.48 mm | 384 × 256 × 160 | 4.20 M | 25 | 618 k | 209 s |
| 1 | 0.24 mm | 768 × 512 × 320 | 33.5 M | 20 | 4.16 M | 835 s |
| 0 | 0.12 mm | 1536 × 1024 × 640 | 268 M | 9 | 30.0 M | ≈ 320 s per iteration |

The compliance goes from 13 769 at the coarsest level to 11 822 on the finest. The first two
finest-level iterations took 471 s and 451 s, including compilation and the band's first
extraction. After that each took about 320 s. The run was stopped after nine iterations on the
finest grid. The front page shows the design after six of them, whose compliance is within
0.05% of the last.

## Run it

```bash
python -u docs/tools/ge_bracket_topopt.py --step ge_bracket_rotated_nonds.step --out run/ \
    --h 0.12 --levels 5 --iters 60,30,25,20,15 --case 3 --volfrac 0.1 \
    --optimizer oc --grid-dtype float32 --threshold 0.05 --save-every 1,1,2,5,5 \
    --smoother chebyshev --sweeps 3 --slabs 4 --slab-weights 0.15,1,1,1 --slab-coarse-tol 0.01
```

The driver needs gmsh to read the STEP. It writes, per level, the part's cell ids, the density
at the saved iterations and `meta.json` with the grids and the history. Run with
`XLA_PYTHON_CLIENT_PREALLOCATE=false`. Without `--slabs` the solve stays on one GPU. The
driver's default optimizer is MMA with an
additional local volume constraint, which grows a porous, bone-like infill.

The front-page viewer is made from one saved iteration:

- `docs/tools/topopt_points.py` averages the density over 4 × 4 × 4 voxel blocks and keeps
  those above 0.15, as the point cloud.
- `docs/tools/topopt_glb.py` extracts the 0.5 density surface as a mesh, the Mesh view.
