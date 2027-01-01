# Solver Guide

This page explains how to configure and use `fe.create_solver` — the central entry point for solving finite element problems in FEAX.

## Basic Usage

Every FEAX solve follows the same pattern:

```python
import feax as fe

# 1. Build the solver
solver = fe.create_solver(problem, bc,
    solver_options=fe.DirectSolverOptions(),
    linear=True,
    traced_params=traced_params)

# 2. Create an initial guess
initial = fe.zero_like_initial_guess(problem, bc)

# 3. Solve
sol = solver(traced_params, initial)
```

The returned `solver` is a callable with a `custom_vjp`, so it composes with `jax.jit`, `jax.grad`, and `jax.vmap`.

By default the solver returns a `fe.Solution` object rather than a bare array (`return_solution=True`). A `Solution` behaves like the flat DOF vector everywhere — arithmetic, `np.asarray`, passing as the next call's `initial_guess` — and adds structured accessors: `sol.dofs` (the raw flat vector), `sol.field(i)` (variable `i` as `(num_nodes, vec)`, replacing `problem.unflatten_fn_sol_list(sol)[i]`), and `sol.node_var(component=...)` (a `(num_nodes,)` node variable ready to feed the next solve's `TracedParams`). Pass `return_solution=False` for the raw flat vector.

`create_solver` has two orthogonal choices, plus an optional preconditioner:

- **How to solve the linear system** — `solver_options`: a **direct** factorization (`DirectSolverOptions`) or a **Krylov** iterative method (`KrylovSolverOptions`).
- **Linear or nonlinear** — the `linear` flag: a single linear solve (`linear=True`) or an adaptive Newton iteration (`linear=False`, the default).
- **How to precondition a Krylov solve** — `preconditioner=`: one callable, `fe.jacobi()`, `fe.amg(...)` (algebraic multigrid) or your own `preconditioner(op) -> M`.

## Solver Options

FEAX has two solver-option classes for `create_solver` — direct and Krylov — with preconditioners for the Krylov one passed as a single callable (`preconditioner=`), plus a dedicated geometric-multigrid solver class for structured grids:

| Option class | Method | Operator | Best for |
|---|---|---|---|
| `fe.DirectSolverOptions()` | Sparse direct factorization (cuDSS on GPU; cholmod / umfpack / spsolve on CPU) | Assembled CSR matrix | Default choice; robust and fast when memory permits |
| `fe.KrylovSolverOptions()` | Krylov iterative (CG / BiCGSTAB / GMRES) | **Matrix-free** (residual JVP) | Memory-bound problems, periodic BCs with `P`, custom residual terms |
| `fe.KrylovSolverOptions()` + `preconditioner=fe.amg(...)` | Krylov preconditioned by smoothed-aggregation **AMG** ([AMJax](https://github.com/vboussange/AMJax) + [PyAMG](https://github.com/pyamg/pyamg)) | Assembled CSR (for the AMG hierarchy) + matrix-free outer Krylov | Large scalar-elliptic problems (Poisson / thermal / diffusion); elasticity via a rigid-body near-null-space. Requires `feax[amg]` |
| `feax.experimental.NarrowBandCMG` ([GMG](#geometric-multigrid-gmg--narrowbandcmg)) | CG preconditioned by **geometric multigrid** (grid-coarsening transfers, MGPCG) | **Matrix-free** on a `StructuredGrid` band (element matrices from a pluggable `Material`) | Very large voxel domains / moving narrow bands (giga-voxel topology optimization). Not a `create_solver` route — a dedicated (experimental) solver class |

This page focuses on **configuring** the solvers and **choosing** between them. For how each one works under the hood — the cuDSS factorization phases, the AMG V-cycle, the matrix-free GMG operator — see [Solver Internals](../solver_internals.mdx).

The distinction is the operator representation:

- **Direct** solvers need the matrix entries (to factorize), so the Jacobian is assembled straight into a deduplicated CSR matrix.
- **Krylov** solvers need only a matrix–vector product. By default the tangent action `J · v` is a forward-mode `jax.jvp` of the residual, so no Jacobian is materialized for the iteration and memory stays low. When a preconditioner has assembled the matrix values anyway, the iteration multiplies with them instead, which is faster; `KrylovSolverOptions(operator=...)` chooses: `"auto"` (the default: assembled values when they exist, else matrix-free), `"matfree"` or `"assembled"`. A preconditioner that needs matrix entries (`fe.jacobi()`, `fe.amg(...)`) asks the solve's operator for them, and the assembly happens on demand — once per solve for the Jacobi diagonal, once at setup for the AMG hierarchy.
- **AMG** is a *preconditioner* of that Krylov solve, not a third solver: a smoothed-aggregation multigrid hierarchy built (on the host, via PyAMG) from an *assembled* sample Jacobian and run on the GPU through AMJax; the outer Krylov applies the current operator. Its near-linear scaling makes it the fastest option for large scalar-elliptic systems, where it overtakes a direct factorization as the problem grows.

### Direct Solvers

```python
# Auto-select: cuDSS on GPU, cholmod/umfpack/spsolve on CPU
solver = fe.create_solver(problem, bc,
    solver_options=fe.DirectSolverOptions(),
    linear=True, traced_params=traced_params)

# Explicit backend
solver = fe.create_solver(problem, bc,
    solver_options=fe.DirectSolverOptions(solver="spsolve"),
    linear=True)
```

Available backends: `"auto"`, `"cudss"`, `"spsolve"`, `"cholmod"`, `"umfpack"`.

:::note cuDSS and `symmetric_elimination=False`
When `symmetric_elimination=False` is used, the Jacobian becomes non-symmetric (GENERAL). The auto-selection detects this and configures cuDSS in LU mode automatically. If you manually specify `DirectSolverOptions(solver="cudss")`, ensure that `CUDSSOptions(matrix_type=...)` matches the actual matrix symmetry.
:::

#### Factorization reuse (`reuse_factorization`)

`DirectSolverOptions(reuse_factorization=True)` (cuDSS only, linear solves with `linear=True`, **off by default**) keeps the cuDSS factorization alive after the forward solve and reuses it instead of factorizing again, in two situations:

- **Forward + adjoint (gradients).** The adjoint solves `Jᵀλ = v`. For a symmetric operator `J = Jᵀ`, so `λ = J⁻¹v` reuses the forward factors — one factorization per `value_and_grad` instead of two.
- **Multiple right-hand sides under `jax.vmap`.** A batch of load cases sharing the same matrix is factorized once and solved as a single multi-RHS cuDSS solve — see [Factorize once, solve many](#factorize-once-solve-many-reuse_factorization).

```python
solver = fe.create_solver(problem, bc,
    solver_options=fe.DirectSolverOptions(solver="cudss", reuse_factorization=True),
    linear=True, traced_params=traced_params)
```

Reuse is applied **only** when the cuDSS `matrix_type` is `SYMMETRIC` or `SPD` (the default is `SYMMETRIC`). A `GENERAL` matrix — a genuinely non-symmetric operator, or one produced by `symmetric_elimination=False` — automatically falls back to two independent factorizations, so the flag is harmless to leave on in that case.

:::caution `reuse_factorization=True` assumes a truly symmetric operator
Reuse substitutes `J⁻¹` for `J⁻ᵀ` in the adjoint, which is exact **only** when `J = Jᵀ`. If the operator is actually non-symmetric but its `matrix_type` is (mis)declared `SYMMETRIC`/`SPD` — e.g. you forced `CUDSSOptions(matrix_type=...)`, or a near-symmetric tangent was detected as symmetric — the **gradient will be wrong**. When you cannot guarantee symmetry, leave `reuse_factorization=False` (the default) or set `matrix_type=GENERAL`.
:::

:::caution Memory: reused factors stay resident
A reused factorization (LU/Cholesky fill-in, plus device copies of the matrix) is held in a process-global cache (`FEAX_CUDSS_FACTOR_CACHE` entries; `import feax` sets it to 1 unless it is already set, the library default being 8) rather than freed after the solve. For large 3D problems the factors can be several GB; on unified-memory devices (e.g. GB10) this can trigger OOM. If memory is the binding constraint, keep `reuse_factorization=False` so each solve frees its factors immediately, or keep the cache small.
:::

Leave it **off** (the default) for: single forward solves with no gradient (nothing to reuse), non-symmetric or uncertain-symmetry operators, memory-tight large problems, and pipelines that interleave many distinct factorizations (a token whose factorization has been evicted from the cache is factorized again at solve time, which costs a full factorization). Turn it **on** when the operator is genuinely symmetric/SPD, you take gradients or `vmap` over many load cases, and the factors fit in memory.

#### Single-precision factorization (`factor_precision`)

`CUDSSOptions(factor_precision="float32")` (cuDSS only, **off by default**) factorizes an fp32 copy of the fp64 matrix and refines every solve in fp64 until the relative residual is below `refine_tol`:

```text
x = M b,   then   x ← x + M (b − A x)   until   ‖b − A x‖ ≤ refine_tol ‖b‖
M: the fp32 cuDSS solve      A x: an fp64 SpMV
```

The solution keeps fp64 accuracy. The factors take half the memory, and the factorization runs at fp32 speed. Only the factorization changes: the matrix, the right-hand side, the solution and the gradients stay fp64.

```python
solver = fe.create_solver(problem, bc,
    solver_options=fe.DirectSolverOptions(
        cudss_options=fe.CUDSSOptions(factor_precision="float32")),
    linear=True, traced_params=traced_params)
```

| Option | Default | Meaning |
|---|---|---|
| `factor_precision` | `"float64"` | `"float32"`: fp32 factorization, fp64 refinement |
| `refine_tol` | `1e-10` | Relative residual at which the refinement stops |
| `refine_maxiter` | `30` | Most refinement corrections per solve |

It works everywhere the direct solver takes `CUDSSOptions`: `create_solver` (linear and Newton), `reuse_factorization=True` (the fp32 factors serve the forward and the adjoint), `jax.grad`, `jax.vmap`, multi-GPU `devices=`, and `create_homogenization_solver` and the `NarrowBandCMG` coarsest level when given `DirectSolverOptions`. Two other cuDSS users take the same choice as a keyword: `create_linear_buckling_solver(..., solver="cudss", factor_precision="float32")`, and `fe.shared_factor(precision="float32")` for batched solves (applied without refinement there, since the CG around it corrects the rounding; see [Batched Solves](../advanced/batched_solves.md)).

The gain is largest on GPUs with few fp64 units. On a GB10, for the elasticity cantilever and a gyroid lattice cell (HEX8, clamped at one end, traction at the other):

| Problem | DOF | fp64 factorization + solve | fp32 factorization + fp64 refinement | Corrections | Factors |
|---|---|---|---|---|---|
| Cantilever | 0.5 M | 11.2 s | 2.5 s | 4 | 6.4 → 3.2 GB |
| Cantilever | 1.0 M | 35.6 s | 7.6 s | 5 | 16.6 → 8.3 GB |
| Cantilever | 2.0 M | out of memory | 21.6 s | 5 | 21.4 GB |
| Gyroid lattice, ρ_min = 1e-6 | 1.0 M | 52.9 s | 8.2 s | 4 | 20.4 → 10.2 GB |

Both columns reach a relative residual of 1e-10 or below. Through `create_solver`, which also assembles the matrix and repeats the symbolic analysis on every call, the 0.5 M cantilever takes 11.3 s in fp64 and 4.2 s in fp32. On a GPU with full fp64 throughput the speed gain is smaller, and the memory saving remains.

:::caution Ill-conditioned matrices
Each correction reduces the error by about `eps_fp32 × cond(A)` (eps_fp32 ≈ 6e-8). Elasticity matrices, including lattices with a void floor of 1e-6, need 3 to 5 corrections. A matrix whose condition number approaches 1e7 refines slowly or not at all: the solve then stops at `refine_maxiter` and FEAX logs a warning with the residual reached. Use `"float64"` for such a matrix.
:::

### Krylov Solvers

```python
solver = fe.create_solver(problem, bc,
    solver_options=fe.KrylovSolverOptions(solver="cg"),
    linear=True, traced_params=traced_params)
```

Available backends: `"auto"`, `"cg"`, `"bicgstab"`, `"gmres"`.

Use `"cg"` for SPD matrices (symmetric problems), `"bicgstab"` or `"gmres"` for general matrices.

Unpreconditioned, convergence relies on the conditioning of the system itself. Add a preconditioner with `preconditioner=` — `fe.jacobi()` scales by the diagonal of each solve's operator (assembled on demand, so it follows e.g. a SIMP stiffness contrast), and `fe.amg(...)` applies a multigrid cycle:

```python
solver = fe.create_solver(problem, bc,
    solver_options=fe.KrylovSolverOptions(solver="cg", tol=1e-10),
    preconditioner=fe.jacobi(),          # or fe.jacobi(shift=1e-8)
    linear=True, traced_params=traced_params)
```

Reach for a direct solver when the problem is well-conditioned and fits in memory, and Krylov when memory is the binding constraint.

### Preconditioners

A preconditioner is **one callable** passed to `create_solver(preconditioner=...)` (and `adjoint_preconditioner=` for the backward-pass solve; it defaults to the forward one). It is called *inside* each Krylov solve with that solve's operator and returns the preconditioner action:

```python
def preconditioner(op: fe.LinearOperator):   # called once per solve, under tracing
    ...                                      # build whatever you need from op
    return lambda r: z                       # M: approximate A⁻¹ applied to r
```

`op` exposes the operator of the current solve: `op.matvec` (always available, matrix-free), `op.values` / `op.indptr` / `op.indices` (the assembled BC-applied CSR triple, assembled on first access) and `op.diag` (its diagonal), plus `op.structure` (the `TracedStructure` or `None`), `op.problem` and `op.bc`. Because the callable runs under tracing, anything built from `op` is rebuilt for every solve and never goes stale. Built-ins:

| Preconditioner | What it builds from `op` |
|---|---|
| `fe.jacobi(shift=1e-12)` | `M = diag(A)⁻¹` from `op.diag` |
| `fe.amg(problem, bc, tp, fe.AMGOptions(...))` | nothing per solve — a fixed AMG V-cycle built once at setup (see below) |
| `lambda op: M` | a fixed `M` you already have |

**Per-call override.** The preconditioner can also be given per call, `solver(tp, u0, preconditioner=P)`, which takes precedence over the one from `create_solver` (`None` keeps it). This is how a pytree preconditioner such as `fe.AMGPreconditioner` becomes a *traced argument* of a jitted solve instead of a closure constant — otherwise every AMG level would be baked into the executable:

```python
P = fe.amg(problem, bc, tp, fe.AMGOptions(near_nullspace="rigid_body"), traced_structure=ts)
solve = jax.jit(lambda tp, ts, P: solver(tp, u0, traced_structure=ts, preconditioner=P))
u = solve(tp, ts, P)
```

It works on `linear=True` solvers and on the standard (traced) Newton path.

### AMG

`fe.amg(problem, bc, traced_params, fe.AMGOptions(...))` builds a smoothed-aggregation algebraic-multigrid (AMG) hierarchy once, from the Jacobian assembled at `traced_params`, via [PyAMG](https://github.com/pyamg/pyamg), and converts it to a JAX-native V-cycle executed on the GPU through [AMJax](https://github.com/vboussange/AMJax). Used as the preconditioner of a `KrylovSolverOptions` solve it is the fastest option for **large scalar-elliptic problems** (Poisson, steady heat conduction, implicit diffusion, the pressure-Poisson step of a flow solver), where its near-linear scaling overtakes a direct factorization as the mesh grows.

Requires the optional dependency: `pip install feax[amg]` (pulls in `amjax` + `pyamg`).

```python
P = fe.amg(problem, bc, traced_params, fe.AMGOptions())
solver = fe.create_solver(problem, bc,
    solver_options=fe.KrylovSolverOptions(solver="cg", tol=1e-8, atol=1e-10, maxiter=500),
    preconditioner=P,
    linear=True, traced_params=traced_params)
```

The outer Krylov method and its tolerances are set by the `KrylovSolverOptions` (`"cg"` for SPD, `"gmres"` for a non-symmetric tangent); the hierarchy — near-null-space, cycle, smoother, coarse solver, rebuild policy — by `fe.AMGOptions`. Pass the same `traced_structure=ts` the solver uses (`fe.amg(..., traced_structure=ts)`), and `projection=P` for a reduced (periodic) solve.

#### Near-null-space (`near_nullspace`)

AMG quality hinges on the operator's **near-null-space** — the low-energy modes the coarse grid must represent. Plain (scalar) AMG works for scalar elliptic problems but **fails on vector elasticity**, which needs the rigid-body modes. `near_nullspace` accepts:

| Value | Meaning |
|---|---|
| `None` (default) | Smart default: rigid-body modes for a single `vec == dim` field (elasticity), else the constant near-null-space |
| `"rigid_body"` | Rigid-body modes built from the mesh node coordinates (6 in 3D, 3 in 2D) — the right choice for continuum elasticity |
| `"constant"` | The constant near-null-space (PyAMG default; correct for scalar Poisson / heat) |
| `"adaptive_sa"` | Estimate the near-null-space numerically (adaptive smoothed aggregation, relaxing `A x = 0`); use when no analytic modes are known. Set `num_nullspace` for the count |
| array `(n_dof, k)` | A user-supplied near-null-space, used verbatim |

```python
# Elasticity: rigid-body modes are auto-generated for vec == dim
P = fe.amg(problem, bc, traced_params, fe.AMGOptions(near_nullspace="rigid_body"))
solver = fe.create_solver(problem, bc,
    solver_options=fe.KrylovSolverOptions(solver="cg", tol=1e-8, atol=1e-10, maxiter=500),
    preconditioner=P,
    linear=True, traced_params=traced_params)
```

#### Nonlinear solves and `rebuild_every`

For Newton solves (`linear=False`) the tangent changes each iteration, so a hierarchy built from the initial tangent can go stale. `AMGOptions.rebuild_every` controls how the hierarchy is refreshed (the near-null-space is always reused):

| `rebuild_every` | Behavior |
|---|---|
| `None` (default) | **Adaptive lag**: reuse the hierarchy across Newton steps and rebuild only when a step's linear residual exceeds `lag_tol`. Few rebuilds, robust for strong nonlinearity. Runs as a host Newton loop (the per-step assembly and solve are individually JIT-compiled). |
| `0` | Keep the hierarchy built by `fe.amg` as a fixed preconditioner for every Newton step. Cheapest, and fully traced — composes with `jax.jit` / `jax.vmap` / `jax.grad`. Best when the operator changes little. |
| `k >= 1` | Rebuild every `k` Newton iterations (fixed lag). Host Newton loop. |

```python
# Large-deformation hyperelasticity: adaptive lag (default) keeps the
# preconditioner fresh as the tangent changes.
P = fe.amg(problem, bc, traced_params,
           fe.AMGOptions(near_nullspace="rigid_body", rebuild_every=None))
solver = fe.create_solver(problem, bc,
    solver_options=fe.KrylovSolverOptions(solver="gmres", restart=50,
                                          tol=1e-8, atol=1e-10, maxiter=500),
    preconditioner=P,
    newton_options=fe.NewtonOptions(),
    traced_params=traced_params)
```

Nothing else is needed: a Newton solver given an AMG preconditioner whose `rebuild_every` is not `0` runs the host loop itself. Outside the Newton loop, `P.rebuild(J_csr)` returns a new preconditioner with a hierarchy rebuilt on the host from a concrete BC-applied CSR Jacobian (e.g. at the current design of a topology optimization).

:::note JIT / vmap with AMG
`rebuild_every=0` is a matrix-free Krylov solve with a fixed AMG preconditioner and is fully traced (`jit` / `vmap` / `grad`). The adaptive-lag and fixed-period Newton paths run a host loop (PyAMG setup cannot be traced) — they JIT each per-iteration kernel and are meant for concrete (non-`vmap`) calls; the adjoint still builds its preconditioner from the converged tangent. Linear solves always use the fixed hierarchy.
:::

AMG is never chosen by auto-selection — it must be requested explicitly with `preconditioner=fe.amg(...)`.

### Geometric Multigrid (GMG) — `NarrowBandCMG`

For domains that live on a **structured voxel grid** (a [`StructuredGrid`](./data_storage.md#structuredgrid--the-implicit-voxel-grid)), FEAX provides a matrix-free geometric multigrid solver, `feax.experimental.NarrowBandCMG`. Unlike the options above it is not a `solver_options` route through `create_solver` — it is a dedicated solver class that exploits the grid structure directly: transfers and smoothers come from grid coarsening (no algebraic setup), every level is matrix-free, and the cost and memory are **O(active band)**, not O(domain). It handles any *linear, symmetric positive definite* law on HEX8 voxels with any number of DOFs per node: the constitutive law is a `Material` — `ScalarMaterial` (one reference element matrix times a per-cell scalar, e.g. SIMP elasticity or conduction) or `KernelMaterial` (built from a FEAX `Problem`'s `tensor_map`, e.g. anisotropic elasticity).

```python
from feax.experimental import NarrowBandCMG

grid   = fe.StructuredGrid((128, 64, 64))
cmg    = NarrowBandCMG(grid, fixed_pred=lambda ni, nj, nk, nx, ny, nz: ni == 0,
                       nu=0.3, penal=3.0)              # default: isotropic SIMP elasticity
levels = cmg.build(active_cells)                    # cells carrying material
b      = cmg.load_vector(levels, tip_nodes, comp=2, value=-1.0)
solver = cmg.create_solver(levels, b)               # None -> cuDSS coarsest level
u      = solver(rho_cells)                          # bare array OR TracedParams
dc     = jax.grad(lambda r: np.dot(b, solver(r)))(rho_cells)   # differentiable
```

The MGPCG iteration is jittable and differentiable (implicit-diff `custom_vjp`), and the coarsest level is solved by cuDSS (`None` / `DirectSolverOptions`) or a matrix-free block-Jacobi Krylov method (`KrylovSolverOptions`, no cuDSS dependency). Where it fits:

| Situation | Use |
|---|---|
| Unstructured mesh | `Direct` / `Krylov` (optionally `preconditioner=fe.amg(...)`) above |
| Structured grid, moderate size | `Direct` (cuDSS) is usually simplest |
| Structured grid, very large / moving active band (topology optimization) | `NarrowBandCMG` — see the [Narrow-Band & Giga-Voxel tutorial](../advanced/narrowband_topology_optimization.md) |

See the [`experimental.cmg` API reference](../api/reference/feax/experimental/cmg.md) for the materials, `n_levels`, `bucket` (recompile amortization for moving bands), and the smoother knobs.

## Automatic Solver Selection

When `solver_options` is omitted or set to `solver="auto"`, FEAX selects a concrete solver from the hardware backend and the matrix properties. The default is `DirectSolverOptions(solver="auto")`: **prefer a direct solver, and use Krylov only when explicitly requested.**

### Selection Flow

```
solver_options=None  (or DirectSolverOptions(solver="auto"))
        │
        ▼
  Assemble sample Jacobian (needs traced_params)
        │
        ▼
  detect_matrix_property(J)
  ┌─────────┬─────────────┬──────────┐
  │   SPD   │  SYMMETRIC  │ GENERAL  │
  └────┬────┴──────┬──────┴────┬─────┘
       │           │           │
       ▼           ▼           ▼
  ┌─── GPU available? ───────────────┐
  │  Yes → cuDSS (Cholesky/LDLT/LU)  │  ← highest priority
  └──────────────────────────────────┘
       │           │           │
       ▼           ▼           ▼
  ┌─── CPU fallback ─────────────────┐
  │  SPD:                            │
  │    cholmod → umfpack → spsolve   │
  │  SYMMETRIC / GENERAL:            │
  │    umfpack → spsolve             │
  └──────────────────────────────────┘
```

:::note Auto-selection assembles a sample Jacobian
Resolving `"auto"` evaluates the Jacobian once to inspect its properties, so pass `traced_params` to `create_solver` when you rely on auto-selection (or specify the solver explicitly to skip the probe).
:::

### Direct Solver Priority

| Priority | Solver | Platform | Matrix types | Method |
|---|---|---|---|---|
| 1 | **cuDSS** | GPU | SPD / SYMMETRIC / GENERAL | Cholesky / LDLT / LU |
| 2 | **cholmod** | CPU | SPD only | Supernodal Cholesky |
| 3 | **umfpack** | CPU | SPD / SYMMETRIC / GENERAL | Multifrontal LU |
| 4 | **spsolve** | CPU | SPD / SYMMETRIC / GENERAL | SciPy sparse LU |

cuDSS adapts its factorization to the matrix property:

- **SPD** → Cholesky (fastest, lowest memory)
- **SYMMETRIC** → LDLT (no pivoting overhead)
- **GENERAL** → LU with partial pivoting

### Krylov Solver Selection

With `KrylovSolverOptions(solver="auto")`, the iterative method is chosen by matrix property:

| Matrix property | Solver | Notes |
|---|---|---|
| SPD | `cg` | Optimal for symmetric positive definite |
| SYMMETRIC | `bicgstab` | Robust for indefinite symmetric systems |
| GENERAL | `gmres` | General-purpose Krylov method |

### Matrix Property Detection

`detect_matrix_property(J)` performs two numerical checks on the assembled Jacobian (it accepts both the `CSRMatrix` from the assembled path and a JAX `BCOO`):

1. **Symmetry test** — compares $\|\mathbf{A}\mathbf{x} - \mathbf{A}^T\mathbf{x}\|$ for a random vector. Skipped when `matrix_view='UPPER'` or `'LOWER'` (symmetry guaranteed by construction).
2. **Positive-definiteness heuristic** — checks that all diagonal entries are positive (necessary but not sufficient for SPD).

### When to Override Auto Selection

| Situation | Recommendation |
|---|---|
| Problem too large for a direct solver (out of memory) | `KrylovSolverOptions()` |
| Large scalar-elliptic problem (Poisson / thermal / diffusion) | `KrylovSolverOptions(solver="cg")` + `preconditioner=fe.amg(problem, bc, tp)` |
| Large elasticity / structural problem | `KrylovSolverOptions(solver="cg")` + `preconditioner=fe.amg(problem, bc, tp, fe.AMGOptions(near_nullspace="rigid_body"))` |
| Need a symmetric solver but using `symmetric_elimination=False` | `DirectSolverOptions(solver="spsolve")` or `"umfpack"` |
| Periodic BCs with prolongation matrix `P` | `KrylovSolverOptions()` (matrix-free, optionally `preconditioner=fe.amg(..., projection=P)`) or `DirectSolverOptions()` (assembled `PᵀJP`), with `projection=P` |
| Structured voxel grid too large even for matrix-free Krylov / moving narrow band | [`feax.experimental.NarrowBandCMG`](#geometric-multigrid-gmg--narrowbandcmg) (GMG, O(band)) |
| Extra residual term (e.g. cohesive interface) | `KrylovSolverOptions()` (hybrid matrix-free) or `DirectSolverOptions()` (assembled sparse tangent) with `extra_residual_fn` |
| Extreme stiffness contrast (ill-conditioned Jacobian) | `DirectSolverOptions(solver="spsolve")` on CPU |

### Numerical Stability: cuDSS vs CPU Direct Solvers

cuDSS (GPU) uses LU factorization tuned for throughput, but its pivoting can be less robust than CPU solvers for extremely ill-conditioned systems. Problems with large stiffness contrasts (e.g. third-medium contact with γ₀ ≈ 1e-6, multi-material topology optimization) may show:

- Newton convergence stalling after the first iteration
- Line search returning very small step sizes (α ≈ 0)
- Residual not decreasing despite a non-zero Newton increment

In such cases, switch to a CPU direct solver with more robust pivoting:

```python
# CPU: SciPy sparse LU (most robust pivoting)
solver_options = fe.DirectSolverOptions(solver="spsolve")

# CPU: UMFPACK multifrontal LU (good balance of speed and stability)
solver_options = fe.DirectSolverOptions(solver="umfpack")
```

## Linear vs. Nonlinear: the `linear` flag

The `linear` flag selects the solve path:

| `linear` | Behavior |
|---|---|
| `True` | A single linear solve `J · Δu = -r`, then `u = u₀ + Δu`. |
| `False` (default) | Adaptive Newton iteration with Armijo line search, run to `NewtonOptions.tol` / `rel_tol` (capped at `max_iter`). |

Both paths are differentiable and compose with `jax.jit` / `jax.vmap` / `jax.grad`.

### Linear Problems (`linear=True`)

For linear elasticity and other linear PDEs, one linear solve is sufficient:

```python
solver = fe.create_solver(problem, bc,
    solver_options=fe.DirectSolverOptions(),
    linear=True, traced_params=traced_params)
sol = solver(traced_params, initial)
```

### Nonlinear Problems (`linear=False`)

For hyperelasticity and other nonlinear problems, use the Newton path (the default):

```python
solver = fe.create_solver(problem, bc,
    solver_options=fe.DirectSolverOptions(),
    newton_options=fe.NewtonOptions(tol=1e-8, max_iter=50),
    traced_params=traced_params)

initial = fe.zero_like_initial_guess(problem, bc)
sol = solver(traced_params, initial)
```

The Newton iteration runs adaptively (it stops as soon as the residual is converged). The forward is a traced `jax.lax.while_loop` — one Newton step per loop body, with no `pure_callback` node — so it composes with `jax.jit` and `jax.vmap` natively while still using data-dependent convergence and line search.

#### Newton Options

`fe.NewtonOptions` controls convergence criteria and line search:

```python
fe.NewtonOptions(
    tol=1e-8,                          # absolute residual tolerance
    rel_tol=1e-8,                      # relative residual tolerance
    max_iter=50,                       # maximum Newton iterations
    line_search_c1=1e-4,               # Armijo sufficient-decrease constant
    line_search_rho=0.5,               # backtracking shrink factor
    line_search_max_backtracks=30,     # max line search steps
    raise_on_line_search_failure=True, # raise if no descent step is found
)
```

`raise_on_line_search_failure=True` raises `NewtonLineSearchError` when Armijo backtracking exhausts `line_search_max_backtracks` without a descent step (effectively `α → 0`). A failed line search almost always signals an inconsistent Jacobian or a bad linear solve, so failing loudly is the safer default; with `False`, the Newton loop stops at that iterate and returns it unconverged. Under `jax.jit` or `jax.vmap` there is no exception either way: the loop stops in the same way.

## Boundary Condition Elimination: `symmetric_elimination`

The `symmetric_elimination` parameter controls how Dirichlet boundary conditions are enforced in the Jacobian matrix. This choice can be critical for Newton convergence in nonlinear problems.

### `symmetric_elimination=True` (default) — Symmetric Elimination

Zeros both BC rows **and** columns in the Jacobian, then sets BC diagonal entries to 1:

$$
\mathbf{K}_\text{mod} = \begin{pmatrix} \mathbf{I} & \mathbf{0} \\ \mathbf{0} & \mathbf{K}_{11} \end{pmatrix}
$$

- Preserves matrix symmetry → symmetric solvers (CG, Cholesky) can be used
- Removes the K₁₀ coupling between BC DOFs and interior DOFs
- Suitable for: fixed BCs, linear problems, and problems where BC values are pre-applied to the initial guess

```python
solver = fe.create_solver(problem, bc,
    solver_options=fe.DirectSolverOptions(),
    linear=True, symmetric_elimination=True)  # default
```

### `symmetric_elimination=False` — Non-symmetric Elimination

Zeros only BC **rows**, keeping BC columns (K₁₀ coupling) intact:

$$
\mathbf{K}_\text{mod} = \begin{pmatrix} \mathbf{I} & \mathbf{0} \\ \mathbf{K}_{10} & \mathbf{K}_{11} \end{pmatrix}
$$

The Newton solver drives BC DOFs to their prescribed values through the modified residual: `res[bc_dof] = sol[bc_dof] - bc_val`.

- Maintains K₁₀ coupling → more accurate Newton linearization
- Produces a non-symmetric Jacobian → CG cannot be used; use `spsolve`, `umfpack`, `bicgstab`, or `gmres`

```python
solver = fe.create_solver(problem, bc,
    solver_options=fe.DirectSolverOptions(solver="spsolve"),
    newton_options=fe.NewtonOptions(tol=1e-6, max_iter=20),
    symmetric_elimination=False,
    traced_params=traced_params)
```

### When to Use `symmetric_elimination=False`

Use non-symmetric elimination when the K₁₀ coupling matters for Newton convergence:

1. **Incremental loading** — BC values change per load step and the previous solution is reused as the initial guess. K₁₀ ensures prescribed displacement changes propagate correctly to interior DOFs.
2. **Large stiffness contrast** — e.g. third-medium contact where the background medium stiffness is scaled by γ₀ ≈ 1e-6. Without K₁₀, the first Newton increment overshoots in soft regions, causing divergence.
3. **Large-deformation nonlinear problems** — where BC DOF displacements are large and strongly coupled to interior DOFs.

:::tip Rule of thumb
If your Newton solver converges with `symmetric_elimination=True`, keep the default — it enables symmetric solvers and is slightly more efficient. Switch to `symmetric_elimination=False` when you see divergence or poor convergence you suspect is caused by the boundary-condition treatment.
:::

## Incremental Loading

For problems where the prescribed displacement or load is applied gradually over several steps, use `bc.replace_vals()` with `symmetric_elimination=False`:

```python
solver = fe.create_solver(problem, bc,
    solver_options=fe.DirectSolverOptions(solver="spsolve"),
    newton_options=fe.NewtonOptions(tol=1e-6, max_iter=20),
    symmetric_elimination=False,
    traced_params=traced_params)

sol = fe.zero_like_initial_guess(problem, bc)

for step in range(1, num_steps + 1):
    # Update prescribed values (same DOF locations, different values)
    scale = step / num_steps
    new_vals = bc.bc_vals.at[move_bc_pos].set(max_disp * scale)
    bc_step = bc.replace_vals(new_vals)

    # Solve with updated BCs, reusing the previous solution as initial guess
    sol = solver(traced_params, sol, bc=bc_step)
```

Key points:

- `bc.replace_vals(new_vals)` creates a new `DirichletBC` with updated values but the same DOF locations — no solver rebuild needed.
- The previous solution `sol` is passed as the initial guess, giving Newton a good starting point.
- The solver's optional `bc=` keyword overrides the BC values without re-compiling.

## Custom Residual Contributions: `extra_residual_fn`

Some problems add a contribution to the global residual that does not come from the standard element weak form — for example a cohesive-zone traction on an interface, or a penalty/contact term. Supply it as `extra_residual_fn(sol_flat) -> residual_flat`:

```python
def cohesive_residual(u_flat):
    # e.g. the gradient of an interface potential, ∂Φ/∂u
    return jax.grad(lambda u: cohesive_energy(u, delta_max))(u_flat)

solver = fe.create_solver(problem, bc,
    solver_options=fe.KrylovSolverOptions(solver='cg', maxiter=200),
    newton_options=fe.NewtonOptions(tol=1e-6, max_iter=1000),
    extra_residual_fn=cohesive_residual,
    linear=False)
```

With `KrylovSolverOptions` this runs a **hybrid matrix-free Newton–Krylov** iteration: FEAX assembles the bulk Jacobian (a CSR matrix, which a `preconditioner=` such as `fe.jacobi()` can use; without one the Krylov solve is unpreconditioned), while the extra term's tangent is applied matrix-free via `jax.jvp`. The combined operator is

$$
\mathbf{J}_\text{total} \cdot \mathbf{v} = \mathbf{J}_\text{bulk} \cdot \mathbf{v} + \mathrm{jvp}(\text{extra\_residual},\, \mathbf{u},\, \mathbf{v}).
$$

With `DirectSolverOptions`, the extra term's sparsity is detected once via automatic sparse differentiation (asdex), colored, and assembled onto the merged (bulk ∪ extra) CSR pattern — the direct solver then factorizes the exact combined tangent.

Requirements: `extra_residual_fn` needs the nonlinear path (`linear=False`) and either `KrylovSolverOptions` or `DirectSolverOptions`; it cannot be combined with `projection`. Dirichlet rows of the extra residual are zeroed automatically.

## Pure-Neumann problems: `nullspace="constant"`

A scalar diffusion problem with only flux (Neumann) boundaries, such as heat conduction with a prescribed heat flow or the forward model of electrical impedance tomography, has no unique solution: adding a constant to `u` on a connected piece of the mesh changes nothing. Pass `nullspace="constant"` with an empty `DirichletBC`:

```python
bc = fe.DirichletBCConfig([]).create_bc(problem)
solver = fe.create_solver(problem, bc, linear=True, traced_params=tp,
                          nullspace="constant")
u = solver(tp)          # ∫u dΩ = 0 on every connected piece
```

The solver pins one node per connected piece to zero, an ordinary Dirichlet row, so the system is nonsingular and every backend applies: cuDSS, CHOLMOD and UMFPACK, CG with Jacobi or AMG, and the Newton path. It then shifts each piece to zero mean, `u ← u − Σ mᵢuᵢ / Σ mᵢ` with nodal weights `mᵢ = ∫φᵢ dΩ`. The shift is linear, so `jax.grad`, `jax.jit`, `jax.vmap` and `fe.vmap` work as usual.

The load must be compatible on each piece, `∫f dΩ + ∮g dΓ = 0`, as the continuous problem requires; then the result is the exact zero-mean solution, whichever node was pinned. An incompatible load has no solution, and the pinned solve returns one that absorbs the mismatch at the pinned node. The option is for one scalar field (`vec=1`); a vector problem without supports, such as free-floating elasticity, has rigid-body modes rather than constants. The call-time `bc=` override is refused, since there are no Dirichlet values to replace. Examples: `examples/basic/potential_flow.py` (flow past a cylinder, checked against the exact solution) and `examples/basic/eit.py` (electrical impedance tomography).

## Periodic Boundary Conditions: the reduced solver

Periodic constraints are imposed with a prolongation matrix `P` that maps a reduced (independent) DOF vector to the full DOF vector, `u = P · u_reduced`. Pass it via `projection=`:

```python
solver = fe.create_solver(problem, bc,
    solver_options=fe.KrylovSolverOptions(solver='cg'),
    linear=True, projection=P)
```

The reduced solver solves the reduced system `Pᵀ J P · u_reduced = -Pᵀ r` and supports two operator representations:

- **`KrylovSolverOptions`** — fully matrix-free: three matvecs (`P`, `J`, `Pᵀ`) per Krylov iteration, no assembled matrix. To precondition it with AMG, build the hierarchy from the reduced operator: `preconditioner=fe.amg(problem, bc, tp, projection=P)`.
- **`DirectSolverOptions`** — the reduced operator `PᵀJP` is *assembled* into a sparse matrix (pattern from a boolean triple product, values from colored probes of the matrix-free action, via asdex) and handed to the direct factorization.

A Dirichlet BC that pins only *part* of a periodic equivalence class (e.g. one node of a tied pair) is contradictory and now raises a `ValueError` at build time — constrain either interior nodes only or the entire class. See [Periodic Boundary Conditions](../advanced/periodic_boundary_conditions.md) for building `P`.

## `MatrixView` for Symmetric Problems

When the problem is symmetric (most single-variable problems with `symmetric_elimination=True`), set `matrix_view='UPPER'` on the Problem to store only the upper triangle of the stiffness matrix. This roughly halves memory and enables optimized solvers (Cholesky):

```python
problem = MyProblem(mesh, vec=3, dim=3, matrix_view='UPPER')
```

:::caution
Do not combine `matrix_view='UPPER'` with `symmetric_elimination=False`, as the modified Jacobian is no longer symmetric.
:::

## Composing with `jax.jit`, `jax.vmap`, and `jax.grad`

Every solver path is built around a `custom_vjp`, so `jax.grad` works on all of them. The linear, Newton and reduced paths also compose with `jax.jit` and `jax.vmap`. Two paths run eagerly on the host and do not: `extra_residual_fn` (the hybrid Newton–Krylov and the direct path with an extra residual), and an AMG preconditioner that rebuilds (`rebuild_every != 0`). The Newton forward pass is a traced `jax.lax.while_loop` (one Newton step per loop body) that vmaps natively as a batched while-loop, so data-dependent convergence and line search remain compatible with tracing.

```python
@jax.jit
def solve(iv, bc_vals):
    return solver(iv, initial, bc=bc.replace_vals(bc_vals))

sol = solve(iv, bc.bc_vals)  # first call triggers compilation
```

### Batched solves with `jax.vmap`

`jax.vmap` batches a solve over different boundary-condition values, material parameters, or loads in one vectorized call. The linear, Newton and reduced paths support it (not the eager paths above).

```python
import jax
import jax.numpy as np
import feax as fe

solver = fe.create_solver(problem, bc,
    solver_options=fe.DirectSolverOptions(),
    linear=True, traced_params=iv)

# Stack bc_vals into a batch (shape: [batch_size, num_bc_dofs])
vals_batch = np.stack([
    bc.bc_vals.at[-1].set(0.1),
    bc.bc_vals.at[-1].set(0.5),
])

solutions = jax.vmap(
    lambda v: solver(iv, initial, bc=bc.replace_vals(v))
)(vals_batch)
# solutions.shape = (batch_size, num_dofs)
```

The `bc=` keyword accepts a `DirichletBC` whose `bc_vals` differ from the original; `bc.replace_vals(v)` produces it. Internally the solver uses **parametric** Jacobian and residual functions that take `bc` as explicit data (rather than capturing it in a closure), so JAX can trace through the BC values under `vmap`.

:::danger BC locations must be identical within a batch
`jax.vmap` can batch over BC **values** (`bc_vals`) only. The BC **locations** (`bc_rows`, `bc_mask`) must be identical across the batch.
:::

This is a structural constraint, not a temporary limitation:

1. **The Jacobian sparsity pattern depends on BC locations** — BC elimination zeros the rows/columns at `bc_rows`. Different BC locations give different sparsity patterns, and `vmap` requires identical array shapes/structures across the batch.
2. **Direct solvers require a shared sparsity structure** — batched cuDSS factorization shares a single set of CSR offsets/columns across the batch; only the values and right-hand side vary.

When you need **different BC locations**, build a separate solver per location pattern and `vmap` within each group:

```python
# Group A: left edge fixed, right edge loaded
bc_a = fe.DirichletBCConfig([
    fe.DirichletBCSpec(location=left_edge, component='all', value=0.),
    fe.DirichletBCSpec(location=right_edge, component='x', value=0.),
]).create_bc(problem)
solver_a = fe.create_solver(problem, bc_a, linear=True, ...)

# Group B: bottom edge fixed, top edge loaded
bc_b = fe.DirichletBCConfig([
    fe.DirichletBCSpec(location=bottom_edge, component='all', value=0.),
    fe.DirichletBCSpec(location=top_edge, component='y', value=0.),
]).create_bc(problem)
solver_b = fe.create_solver(problem, bc_b, linear=True, ...)

# vmap within each group (values vary, locations fixed)
sols_a = jax.vmap(lambda v: solver_a(iv, bc=bc_a.replace_vals(v)))(vals_batch_a)
sols_b = jax.vmap(lambda v: solver_b(iv, bc=bc_b.replace_vals(v)))(vals_batch_b)
```

The construction cost (assembly, symbolic factorization) is paid once per BC-location pattern; within each group all `bc_vals` solves are batched efficiently.

#### Factorize once, solve many (`reuse_factorization`)

When the batched axis changes only the **right-hand side** — different `bc_vals`, loads, or source terms on the *same* matrix — add `reuse_factorization=True` (cuDSS). JAX keeps the unbatched matrix out of the batch, so FEAX factorizes **once** and solves the whole batch as a single multi-RHS cuDSS solve, in both the forward and the adjoint pass:

```python
solver = fe.create_solver(problem, bc,
    solver_options=fe.DirectSolverOptions(solver="cudss", reuse_factorization=True),
    linear=True, traced_params=iv)

solutions = jax.vmap(lambda v: solver(iv, initial, bc=bc.replace_vals(v)))(vals_batch)
grads     = jax.vmap(jax.grad(loss))(vals_batch)
```

The `vmap` wall-clock then stays almost flat in the batch size `B` — one factorization amortized over `B` cheap solves, instead of `B` independent factor-and-solve calls. On a ~50k-DOF elasticity problem this is ≈15–25× faster at `B = 32` for both the forward solve and `value_and_grad`. No new API is needed; the reuse happens transparently inside `jax.vmap`.

:::note Only when the matrix is shared across the batch
This fast path needs the matrix to be **invariant** across the batch (load / BC-value / source-term studies). If the batched parameter changes the matrix itself — per-sample material or density, as in topology optimization — each sample needs its own factorization, and FEAX falls back to factorizing per batch element automatically. See [Factorization reuse](#factorization-reuse-reuse_factorization), or use `fe.vmap` below, which solves such a batch with one shared factorization instead.
:::

Without `reuse_factorization`, `jax.vmap` still works but re-factorizes each batch element, so a batch of same-matrix load cases sees little speedup — the flag is what turns `vmap` into factor-once / solve-many.

### Batching: load cases vs designs (`fe.vmap`)

`jax.vmap` does not know what a batch means. If the batched parameters change only the right-hand side (load cases on one design), a direct solver should factorize once and back-substitute every case; if they change the stiffness matrix (one design per case), `jax.vmap` of a direct solver factorizes every case and holds all `N` factorizations at once — an A100 runs out of memory at `N = 10` for 254k DOF. `fe.vmap` batches a solver (linear, or the traced Newton solver) over its `TracedParams`, detects which of the two it is (a JVP of the assembled matrix with respect to the batched leaves at the solver's sample parameters) and picks the solve:

- **rhs batch** (same matrix): plain `jax.vmap` of the solver — with a direct solver, one factorization and a multi-RHS solve.
- **lhs batch** (one matrix per case): all `N` matrices are assembled on the shared sparsity pattern and solved together by batched conjugate gradients, preconditioned by one shared cuDSS factorization of their mean (`fe.shared_factor()`, or `fe.jacobi()` without cuDSS). `chunk=C` bounds the memory to `C` matrices at a time, `share=S` sets how many cases share one factorization (by default one per chunk; with `fe.shared_factor()` the group mean is accumulated chunk by chunk, so `share=N, chunk=4` is one factorization for the whole batch with 4 matrices in memory), and `return_info=True` reports the CG iterations of every case. `batched.factorize(...)` returns the group factorizations, and `batched(..., factors=factors)` reuses them across calls (e.g. optimization iterations) without factorizing again.

```python
solver = fe.create_solver(problem, bc, fe.DirectSolverOptions(), linear=True,
                          traced_params=tp0, traced_structure=ts)

# same design, N tractions -> rhs: factorize once, solve N right-hand sides
loads_batch = fe.vmap(solver, in_axes=fe.TracedParams(volume_vars=(None,), surface_vars=[(0,)]))
U = loads_batch(fe.TracedParams(volume_vars=(E,), surface_vars=[(loads,)]), u0, ts)       # (N, n)

# N modulus fields -> lhs: batched CG with one shared factorization per group of 10
designs = fe.vmap(solver, in_axes=0, chunk=10, return_info=True)
U, info = designs(fe.TracedParams(volume_vars=(E_batch,), surface_vars=[(loads,)]), u0, ts)
```

The returned callable is differentiable (the adjoint batch is solved the same way) and jit-able; under `jax.jit`, pass the `TracedStructure` (and other mesh-sized arrays) as arguments of the jitted function, so they are not compiled in as constants. It takes the `fe.Solver` object from `create_solver(..., traced_params=tp)`, linear or the traced Newton solver (one shared factorization of the mean tangent per Newton step). See [Batched Solves: feax.vmap](../advanced/batched_solves.md) for `in_axes`, the options, custom batch-level preconditioners and the limitations.

### Gradients with `jax.grad`

All solver paths implement `jax.custom_vjp`. The backward pass uses the **implicit function theorem**: instead of differentiating through the Newton iterations, it solves a single adjoint linear system, giving exact gradients efficiently.

| Parameter | Differentiable | Notes |
|---|---|---|
| `TracedParams` (material params, loads) | Yes | All solver paths |
| `bc_vals` (BC prescribed values) | Yes | Pass `bc=bc.replace_vals(...)` |
| `initial_guess` | No | Gradient is `None` (not meaningful) |

To differentiate with respect to BC values, pass `bc=` built from `replace_vals`:

```python
def loss(bc_vals_arg):
    sol = solver(iv, initial, bc=bc.replace_vals(bc_vals_arg))
    return np.sum(sol ** 2)

grad_bc = jax.grad(loss)(bc.bc_vals)
```

#### Gradient correctness with `symmetric_elimination`

With `symmetric_elimination=True` (the default), the forward Jacobian uses symmetric elimination, which zeros the BC coupling columns (K₁₀). The backward pass automatically corrects the adjoint solution at BC DOFs so that gradients w.r.t. `bc_vals` stay exact — no user action is required, and the correction preserves compatibility with symmetric solvers (CG, Cholesky).

:::tip Verifying gradients
For critical applications, check analytic gradients against finite differences:

```python
analytic = jax.grad(loss)(bc_vals)

eps = 1e-5
for i in range(len(bc_vals)):
    p1 = bc_vals.at[i].add(eps)
    p2 = bc_vals.at[i].add(-eps)
    fd = (loss(p1) - loss(p2)) / (2 * eps)
    print(f"  i={i}: analytic={float(analytic[i]):.8f}, fd={float(fd):.8f}")
```
:::

## Summary

| Scenario | `linear` | `symmetric_elimination` | Solver options |
|---|---|---|---|
| Linear, fixed BCs | `True` | `True` | `DirectSolverOptions()` |
| Nonlinear, fixed BCs | `False` | `True` | `DirectSolverOptions()` |
| Nonlinear, incremental loading | `False` | `False` | `DirectSolverOptions(solver="spsolve")` |
| Large / memory-bound problem | `True`/`False` | `True` | `KrylovSolverOptions()` |
| Large scalar-elliptic (Poisson / thermal) | `True`/`False` | `True` | `KrylovSolverOptions()` + `preconditioner=fe.amg(problem, bc, tp)` |
| Large elasticity / structural | `True`/`False` | `True` | `KrylovSolverOptions()` + `preconditioner=fe.amg(..., fe.AMGOptions(near_nullspace="rigid_body"))` |
| Periodic BCs (prolongation `P`) | `True` | `True` | `KrylovSolverOptions()` (or `DirectSolverOptions()`) with `projection=P` |
| Extra residual term (cohesive) | `False` | — | `KrylovSolverOptions()` or `DirectSolverOptions()` with `extra_residual_fn` |
| Batched parameter study | `True`/`False` | `True` | any (all paths vmap) |
| Many load cases (same matrix), `vmap` | `True` | `True` | `DirectSolverOptions(solver="cudss", reuse_factorization=True)` |
| Many designs (one matrix each), batched | `True` | `True` | `fe.vmap(solver, chunk=C)` — batched CG with `fe.shared_factor()` (see [Batched Solves](../advanced/batched_solves.md)) |
