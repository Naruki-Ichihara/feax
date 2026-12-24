# Scale: one direct solve on several GPUs

A sparse direct solver is robust: one factorization and the solve is exact to round-off, for
any mesh, an ill-conditioned tangent or an indefinite one. What it costs is memory. The
factors of a 3D problem grow much faster than the matrix, and on one GPU they run out of room
first. cuDSS's multi-GPU (MG) mode spreads one factorization over the GPUs of a machine.
FEAX passes it through, on any mesh, forward and backward.

## Turn it on

Name the GPUs in `CUDSSOptions(devices=...)`. Nothing else in the problem changes. This is the
front page's example: a TET4 cylinder (108 982 elements), clamped at one end, with a
transverse traction on the other.

```python
import jax, jax.numpy as np
import feax as fe

mesh = fe.mesh.cylinder_mesh(5., 100., axis=(1., 0., 0.), mesh_size=0.5)  # TET4
x0, x1 = mesh.points[:, 0].min(), mesh.points[:, 0].max()
left, right = (lambda p: np.isclose(p[0], x0)), (lambda p: np.isclose(p[0], x1))
E, nu = 70e3, 0.3

class Elasticity(fe.problem.Problem):
    def get_tensor_map(self):
        def stress(u_grad, *args):
            mu, lmbda = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
            eps = 0.5 * (u_grad + u_grad.T)
            return lmbda * np.trace(eps) * np.eye(3) + 2 * mu * eps
        return stress
    def get_surface_maps(self):
        return [lambda u, x, traction: np.array([0., 0., traction])]

problem = Elasticity(mesh, vec=3, dim=3, ele_type="TET4", location_fns=[right])
clamp = fe.DirichletBCSpec(location=left, component="all", value=0.)
bc = fe.DirichletBC.from_specs(problem, [clamp])
load = fe.TracedParams.create_uniform_surface_var(problem, 1e-3)
params = fe.TracedParams(volume_vars=(), surface_vars=[(load,)])

gpus = fe.CUDSSOptions(devices=(0, 1, 2, 3))      # one factorization across 4 GPUs
opts = fe.DirectSolverOptions(solver="cudss", cudss_options=gpus)
solver = fe.create_solver(problem, bc, solver_options=opts, linear=True, traced_params=params)
```

The matrix and the right-hand side live on `device_id`, the first of `devices` unless you
name another one from the list. cuDSS spreads the factors over all of the listed GPUs.
`devices=None`, the default, is the single-GPU solver.

## Backward through the same GPUs

The solve is a JAX function. Its adjoint is a solve with the same matrix, and FEAX runs it
through the same MG factorization, so `jax.grad` uses the same GPUs:

```python
u0 = fe.zero_like_initial_guess(problem, bc)

u = solver(params, u0)                                          # forward, across the GPUs
grads = jax.grad(lambda p: np.sum(solver(p, u0) ** 2))(params)  # adjoint, across the same GPUs
```

On 4 × H100 this example gives the same answer on one GPU and on four. The relative
difference is $3.0\times10^{-12}$ in the displacement and $3.4\times10^{-12}$ in the
gradient with respect to the traction. The test `tests/test_cudss_mg.py` checks the same on
two GPUs for a HEX8 box. It is skipped on a machine with one GPU.

## How far it reaches

These are timed on one node with 4 × H100 80 GB. The matrices are symmetric positive definite
and stored as the upper triangle, factorized by Cholesky. The elasticity problem is HEX8,
$\nu = 0.3$, on an $n^3$-cell box clamped on one face, with $3(n+1)^3$ unknowns. The table gives
the time of a refactorization, the median of three, with the analysis kept. A dash means that
size was not run.

| unknowns | 1 GPU | 2 GPUs | 3 GPUs | 4 GPUs |
|---:|---:|---:|---:|---:|
| 823 875 | 0.83 s | 0.52 s | 0.49 s | 0.33 s |
| 1 594 323 | 2.72 s | 1.60 s | 1.90 s | 1.03 s |
| 3 090 903 | out of memory | 5.24 s | 5.27 s | 3.79 s |
| 4 102 893 | — | — | — | 7.66 s |
| 5 314 683 | — | — | — | 16.5 s |
| 6 744 273 | — | — | — | out of memory |

At 1.59 M unknowns one GPU already holds 44 GB. At 3.09 M it runs out of memory, while two or
three GPUs need about 65 GB each and four need 33 GB each. Four GPUs reach 5.31 M unknowns, with
factors of $2.5\times10^{10}$ nonzeros and at most 67 GB on any GPU. At 6.74 M the
factorization fails for lack of memory.

The Poisson problem (7-point Laplacian on an $n^3$ grid, one unknown per node) has sparser
factors and reaches further:

| unknowns | 1 GPU | 2 GPUs | 3 GPUs | 4 GPUs |
|---:|---:|---:|---:|---:|
| 2 097 152 | 1.30 s | 0.74 s | 0.79 s | 0.49 s |
| 4 096 000 | 4.23 s | 2.34 s | 2.96 s | 1.73 s |
| 8 000 000 | out of memory | out of memory | 14.5 s | 7.36 s |
| 9 938 375 | — | — | — | 11.9 s |
| 12 167 000 | — | — | — | 19.2 s |
| 13 824 000 | — | — | — | out of memory |

The analysis (reordering and symbolic factorization) does not get faster with more GPUs: at
3.09 M unknowns it takes about 100 s on two, three and four. On four GPUs it is 24 s at 0.82 M unknowns, 101 s at 3.09 M and
185 s at 5.31 M. A run that refactorizes the same pattern many times pays for it once. FEAX's
cuDSS path currently analyses again on every solver call, so for large systems that analysis
time is part of every solve.

The timing script, [`examples/benchmark/spineax_mg_bench.py`](https://github.com/Naruki-Ichihara/feax/blob/main/examples/benchmark/spineax_mg_bench.py), calls spineax directly. It times the analysis, the refactorization and the solve for the
ordinary single-GPU handle and for MG mode on one to four GPUs, and records the memory of every
GPU after factorization.

## What you need

- A spineax built with cuDSS MG mode: its `analyze` takes `devices`. The PyPI release does not
  have it yet; build it from the fork that does, after FEAX and with `--no-deps` as in
  [Installation](../getting-started/installation.md):

  ```bash
  pip install --no-deps lineax
  pip install --no-build-isolation --no-deps git+https://github.com/Naruki-Ichihara/spineax.git
  ```

  Without it FEAX raises a `RuntimeError` that says so, rather than quietly solving on one GPU.
- Run with `XLA_PYTHON_CLIENT_PREALLOCATE=false`, so that XLA does not reserve the memory of
  the other GPUs before cuDSS needs it.

For structured grids too large for any direct solver, FEAX has matrix-free multigrid on a
narrow band, also split over several GPUs. See
[Giga-voxel topology optimization](gigavoxel_topology_optimization.md).
