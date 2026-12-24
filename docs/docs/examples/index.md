# Examples

The front page shows what FEAX does. Each page here explains one of its examples: the model,
the method, the code that ran, and where the numbers come from, so you can run it again or
change it for your own problem.

- **[The load is an argument](load_as_argument.md)**: Spot, a TET4 cow, whose head follows
  your pointer. Three unit-load solves are combined on the GPU by linearity, so every frame is
  a new load case without a new solve.
- **[Scale: one direct solve on several GPUs](multi_gpu_direct.md)**: cuDSS's multi-GPU mode,
  how to turn it on with `CUDSSOptions(devices=...)`, how far it reaches on 4 × H100, and the
  adjoint through the same factorization.
- **[Giga-voxel topology optimization](gigavoxel_topology_optimization.md)**: the GE jet engine
  bracket on a billion-voxel grid on one machine. It uses a narrow band, matrix-free multigrid
  split into slabs over four GPUs, and a coarse-to-fine ladder.
- **[Flow meets structure](fluid_structure_coupling.md)**: a soft flap in a 3D channel.
  XLB's lattice Boltzmann flow loads FEAX's HEX8 model of the flap, one way, with each code
  in its own Tesseract. The compliance gradient comes back through the Tesseract's VJP.
- **[Nonlinear, past the peak: a kink band](kink_band.md)**: a carbon/epoxy cell compressed
  along its fibers with a J2 deformation-theory resin. Arc-length continuation follows the
  load over the peak and through the snap-back into a kink band.

The speed comparison with the other GPU finite element codes is on the
[benchmarks](../benchmarks.mdx) page.
