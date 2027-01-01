# Lattice Structure Homogenization

import Figure from '@site/src/components/Figure';

This tutorial demonstrates computational homogenization of lattice structures using FEAX's `flat` toolkit. We compute the effective stiffness tensor of a BCC (Body-Centered Cubic) lattice using periodic boundary conditions and graph-based structure definition.

## Overview

**Computational homogenization** determines effective material properties of periodic microstructures by:

1. Defining a representative unit cell with periodic boundary conditions
2. Applying prescribed macroscopic strain states
3. Computing volume-averaged stress response
4. Assembling the homogenized stiffness tensor $\mathbf{C}_{\text{hom}}$

The relation between average stress and strain: $\langle \boldsymbol{\sigma} \rangle = \mathbf{C}_{\text{hom}} : \langle \boldsymbol{\epsilon} \rangle$

## The `feax.flat` Toolkit

FEAX provides the `flat` module for periodic structures and homogenization:

```python
import feax.flat as flat
```

**Key modules:**

- **`flat.unitcell`** - Unit cell base class with boundary detection
- **`flat.graph`** - Graph-based lattice structure generation
- **`flat.pbc`** - Periodic boundary condition utilities
- **`flat.solver`** - Specialized homogenization solvers
- **`flat.utils`** - Visualization tools (stiffness sphere, etc.)

## Problem Setup

### Material Properties

```python
import feax as fe
import feax.flat as flat
import jax.numpy as np

E_base = 210e9  # Pa (steel)
nu = 0.3
mesh_size = 0.1
```

### Linear Elasticity Problem

```python
class LinearElasticity(fe.problem.Problem):
    def get_tensor_map(self):
        def stress(u_grad, E, nu_val):
            mu = E / (2.0 * (1.0 + nu_val))
            lmbda = E * nu_val / ((1 + nu_val) * (1 - 2 * nu_val))
            epsilon = 0.5 * (u_grad + u_grad.T)
            return lmbda * np.trace(epsilon) * np.eye(self.dim) + 2 * mu * epsilon
        return stress
```

## Unit Cell Definition

Use `flat.unitcell.UnitCell` to define the computational domain:

```python
class BCCUnitCell(flat.unitcell.UnitCell):
    """BCC lattice unit cell."""

    def mesh_build(self, mesh_size):
        return fe.mesh.box_mesh(size=1.0, mesh_size=mesh_size, element_type='HEX8')

# Create unit cell
unitcell = BCCUnitCell(mesh_size=mesh_size)
mesh = unitcell.mesh
```

**Key features of `UnitCell`:**
- Automatically computes bounding box (`unitcell.lb`, `unitcell.ub`)
- Provides boundary detection methods (`is_corner`, `is_edge`, `is_face`)
- Generates mapping functions for periodic pairings
- Compatible with `flat.pbc.periodic_bc_3D()`

## Graph-Based Lattice Structure

Use `flat.graph` to define strut-based lattice structures:

```python
# Define BCC lattice: 8 corners + 1 center node
corners = np.array([[i, j, k] for i in [0, 1] for j in [0, 1] for k in [0, 1]], dtype=np.float32)
center = np.array([[0.5, 0.5, 0.5]], dtype=np.float32)
nodes = np.vstack([corners, center])

# BCC edges: all corners connect to center
edges = np.array([[i, 8] for i in range(8)])

# Create problem first
problem = LinearElasticity(mesh=mesh, vec=3, dim=3, ele_type='HEX8', location_fns=[])

# Create lattice density field using graph (node-based)
lattice_func = flat.graph.create_lattice_function(nodes, edges, radius=0.1)
rho = flat.graph.create_lattice_density_field_nodal(problem, lattice_func,
                                                    density_solid=1.0, density_void=1e-6)
```

**How `flat.graph` works:**

1. **`create_lattice_function(nodes, edges, radius)`** - Creates function that evaluates if point is near any strut
2. **`create_lattice_density_field_nodal(problem, lattice_func, ...)`** - Evaluates the lattice at each mesh **node**
3. Returns a node-based density array `(num_nodes,)`; the assembler interpolates these nodal values to quadrature points via the element shape functions, giving a smoother density field than the element-centroid variant

:::note Nodal vs. element density
`create_lattice_density_field_nodal` returns one value **per node** `(num_nodes,)`. The
element-centroid variant `create_lattice_density_field` returns one value **per cell**
`(num_elements,)` instead — use whichever matches how you want the density interpolated.
:::

**Advantages:**
- Clean node-edge representation
- Differentiable through JAX
- Efficient vectorized evaluation
- Works with arbitrary lattice topologies

## Periodic Boundary Conditions

Use `flat.pbc.periodic_bc_3D()` for full 3D periodicity:

```python
pairings = flat.pbc.periodic_bc_3D(unitcell, vec=3, dim=3)
P = flat.pbc.prolongation_matrix(pairings, mesh, vec=3)
```

**What `periodic_bc_3D()` does:**
- Creates pairings for all 3 face pairs (x, y, z directions)
- Creates pairings for the 9 edge pairs (three slave edges along each axis)
- Creates pairings for all 7 corner pairs (origin excluded)
- Total: 19 geometric pairings × 3 components = 57 periodic constraints

The prolongation matrix $\mathbf{P}$ maps reduced DOFs to full DOFs:

$$
\mathbf{u}_{\text{full}} = \mathbf{P} \, \mathbf{u}_{\text{reduced}}
$$

## Internal Variables with Density

The density-dependent Young's modulus is built directly from the nodal `rho`:

```python
bc_config = fe.DCboundary.DirichletBCConfig([])
bc = bc_config.create_bc(problem)

# Density-based Young's modulus (rho is nodal, from create_lattice_density_field_nodal)
E_field = E_base * rho
nu_field = fe.traced_params.TracedParams.create_cell_var(problem, nu)
traced_params = fe.traced_params.TracedParams(volume_vars=(E_field, nu_field), surface_vars=())
```

**Notes:**
- `E_field` is nodal `(num_nodes,)` — the assembler interpolates it to quadrature points.
- `nu_field` is a uniform per-cell value via `create_cell_var`; FEAX handles a mix of nodal and cell volume variables, dispatching each by its length.

:::note
`E_field` is computed directly as `E_base * rho` since `rho` already carries the spatial
variation. The `create_cell_var` helper is only for promoting a uniform scalar (like `nu`)
to a per-cell array.
:::

## Homogenization Solver

Use `flat.solver.create_homogenization_solver()` to compute $\mathbf{C}_{\text{hom}}$:

The solver below is matrix-free CG, the default. With `DirectSolverOptions()` (cuDSS) the solver instead factorizes the regularized $\mathbf{P}^T\mathbf{K}\mathbf{P}$ once and reuses it for every strain case and the adjoints; it falls back to Krylov if cuDSS is unavailable. `DirectSolverOptions(cudss_options=fe.CUDSSOptions(factor_precision="float32"))` makes that one factorization fp32 and refines every solve in fp64 (see [Single-precision factorization](../getting-started/solver.md#single-precision-factorization-factor_precision)). `fe.vmap` batches a homogenization solver over designs (see [Batched Solves](batched_solves.md)).

```python
solver_options = fe.KrylovSolverOptions(
    solver="cg", tol=1e-10, atol=1e-10, maxiter=10000, verbose=True
)

compute_C_hom = flat.solver.create_homogenization_solver(
    problem, bc, P, mesh, solver_options=solver_options, dim=3
)

result = compute_C_hom(traced_params)
C_hom = result.C_hom
```

**How it works:**

For 3D, the solver:
1. Applies 6 unit strain cases: $\epsilon_{11}, \epsilon_{22}, \epsilon_{33}, \gamma_{23}, \gamma_{13}, \gamma_{12}$
2. Solves each case with periodic BCs: $\mathbf{K} \mathbf{u} = -\mathbf{K} \mathbf{u}_{\text{macro}}$
3. Computes volume-averaged stress: $\langle \boldsymbol{\sigma} \rangle$
4. Assembles stiffness matrix: $\mathbf{C}_{\text{hom}}$ (6×6 in Voigt notation)

The 6 strain cases are solved independently via `jax.lax.map` (not `vmap`): the cases converge at different iteration counts, and a vmapped Krylov loop would keep iterating every case until all converge, numerically corrupting the already-converged cases on the singular (rigid-translation) reduced system.

:::caution Leave the DirichletBC empty — do NOT pin a node
The correct configuration is an **empty** `DirichletBCConfig([])` with full periodicity. The reduced system is singular (rigid translations) but consistent, and the Krylov solve handles it. Pinning a node to suppress the translations is wrong: the affine initial guess $\mathbf{u}_\text{macro}$ does not satisfy the pin, which corrupts the fluctuation field around the pinned node — invisible for a homogeneous cell, but it gives a wrong $\mathbf{C}_\text{hom}$ for a heterogeneous one. In addition, a Dirichlet BC on part of a periodic equivalence class now raises a `ValueError` at solver-build time.
:::

**Key properties:**
- Fully differentiable w.r.t. `traced_params` (topology optimization)
- Uses affine displacement method for efficiency
- Automatically handles periodic constraints via $\mathbf{P}$ matrix

## JIT Compilation Benchmark

The homogenization solver supports JAX JIT compilation for significant speedups:

```python
import jax
import time

# Without JIT
t0 = time.time()
result = compute_C_hom(traced_params)
jax.block_until_ready(result)
t_no_jit = time.time() - t0

# With JIT (1st call = compile + run)
compute_C_hom_jit = jax.jit(compute_C_hom)

t0 = time.time()
result = compute_C_hom_jit(traced_params)
jax.block_until_ready(result)
t_jit_compile = time.time() - t0

# With JIT (2nd call = cached)
t0 = time.time()
result = compute_C_hom_jit(traced_params)
jax.block_until_ready(result)
t_jit_cached = time.time() - t0

C_hom = result.C_hom
```

:::tip
After the first JIT-compiled call (which includes compilation overhead), subsequent calls use the cached compiled version and run significantly faster.
:::

## Extract Engineering Constants

For cubic symmetry materials:

```python
C11 = C_hom[0, 0]
C12 = C_hom[0, 1]
C44 = C_hom[3, 3]

# Effective Young's modulus (assuming cubic symmetry)
E_eff = (C11 - C12) * (C11 + 2*C12) / (C11 + C12)
nu_eff = C12 / (C11 + C12)
G_eff = C44

print(f"Effective Young's modulus: {E_eff/1e9:.2f} GPa")
print(f"Effective Poisson's ratio: {nu_eff:.3f}")
print(f"Effective shear modulus: {G_eff/1e9:.2f} GPa")
print(f"Relative stiffness (E_eff/E_base): {E_eff/E_base:.3f}")
```

## Visualization

### Save Lattice Structure

```python
import os

output_dir = os.path.join(os.path.dirname(__file__), "data", "vtk")
os.makedirs(output_dir, exist_ok=True)

lattice_file = os.path.join(output_dir, "bcc_lattice_structure.vtu")
fe.utils.save_sol(
    mesh=mesh,
    sol_file=lattice_file,
    point_infos=[("density", rho)]
)
```

### Visualize Stiffness Sphere

Use `flat.utils.visualize_stiffness_sphere()` for directional stiffness:

```python
sphere_file = os.path.join(output_dir, "bcc_stiffness_sphere.vtk")
flat.utils.visualize_stiffness_sphere(
    C_hom,
    output_file=sphere_file,
)
```

The stiffness sphere shows Young's modulus in each direction:

$$
E(\mathbf{n}) = \frac{1}{\mathbf{n}^T \mathbf{C}_{\text{hom}}^{-1} \mathbf{n}}
$$

**Interpretation:**
- Sphere radius = directional stiffness
- Perfectly spherical = isotropic material
- Elongated = anisotropic (stiffer in certain directions)

## Result

<Figure plot src="/img/tutorials/lattice_homogenization.png" alt="The BCC unit cell with its eight struts meeting at the centre, and the surface of its directional Young's modulus, stiffest along the body diagonals and softest along the cube axes">

**a**, The BCC unit cell of the complete code below: eight struts of radius 0.1 from the corners to the centre (drawn here as the geometry that `flat.graph` turns into the nodal density field). **b**, Directional Young's modulus $E(\mathbf n) = 1 / (\mathbf n \mathbf n : \mathbf S : \mathbf n \mathbf n)$ of the homogenized stiffness, $\mathbf S = \mathbf C_{\mathrm{hom}}^{-1}$, plotted as the surface at distance $E(\mathbf n)$ from the origin in direction $\mathbf n$ and coloured by the same value. It bulges along the body diagonals $\langle 111 \rangle$, the directions of the struts ($0.098\,E_{\mathrm{base}}$), and dips along the cube axes ($0.046\,E_{\mathrm{base}}$, the $E_{\mathrm{eff}}$ printed by the code): a Zener ratio $2C_{44}/(C_{11}-C_{12}) = 2.4$.

</Figure>

The script that draws this figure is [`docs/figures/lattice_homogenization.py`](https://github.com/Naruki-Ichihara/feax/blob/main/docs/figures/lattice_homogenization.py).

## Complete Code

This is the code of the steps above in one file. The script `examples/advance/lattice_homogenization.py` is a variant of it: it uses a different material, cell size and strut radius, and no JIT timing.

```python
import os
import time

import jax
import jax.numpy as np

import feax as fe
import feax.flat as flat

# Material properties
E_base = 210e9  # Pa (steel)
nu = 0.3
mesh_size = 0.1

class LinearElasticity(fe.problem.Problem):
    def get_tensor_map(self):
        def stress(u_grad, E, nu_val):
            mu = E / (2.0 * (1.0 + nu_val))
            lmbda = E * nu_val / ((1 + nu_val) * (1 - 2 * nu_val))
            epsilon = 0.5 * (u_grad + u_grad.T)
            return lmbda * np.trace(epsilon) * np.eye(self.dim) + 2 * mu * epsilon
        return stress

class BCCUnitCell(flat.unitcell.UnitCell):
    """BCC lattice unit cell."""

    def mesh_build(self, mesh_size):
        return fe.mesh.box_mesh(size=1.0, mesh_size=mesh_size, element_type='HEX8')

# Create unit cell
unitcell = BCCUnitCell(mesh_size=mesh_size)
mesh = unitcell.mesh

# Define BCC lattice structure
corners = np.array([[i, j, k] for i in [0, 1] for j in [0, 1] for k in [0, 1]], dtype=np.float32)
center = np.array([[0.5, 0.5, 0.5]], dtype=np.float32)
nodes = np.vstack([corners, center])
edges = np.array([[i, 8] for i in range(8)])

# Create problem and density field
problem = LinearElasticity(mesh=mesh, vec=3, dim=3, ele_type='HEX8', location_fns=[])
lattice_func = flat.graph.create_lattice_function(nodes, edges, radius=0.1)
rho = flat.graph.create_lattice_density_field_nodal(problem, lattice_func, density_solid=1.0, density_void=1e-6)

# Periodic boundary conditions
pairings = flat.pbc.periodic_bc_3D(unitcell, vec=3, dim=3)
P = flat.pbc.prolongation_matrix(pairings, mesh, vec=3)

# Boundary conditions and internal variables
bc = fe.DCboundary.DirichletBCConfig([]).create_bc(problem)
E_field = E_base * rho  # rho is nodal, from create_lattice_density_field_nodal
nu_field = fe.traced_params.TracedParams.create_cell_var(problem, nu)
traced_params = fe.traced_params.TracedParams(volume_vars=(E_field, nu_field), surface_vars=())

# Homogenization
solver_options = fe.KrylovSolverOptions(solver="cg", tol=1e-10, atol=1e-10, maxiter=10000, verbose=True)
compute_C_hom = flat.solver.create_homogenization_solver(
    problem, bc, P, mesh, solver_options=solver_options, dim=3
)

# Benchmark: without JIT
t0 = time.time()
result = compute_C_hom(traced_params)
jax.block_until_ready(result)
t_no_jit = time.time() - t0

# Benchmark: with JIT (1st call = compile + run)
compute_C_hom_jit = jax.jit(compute_C_hom)
t0 = time.time()
result = compute_C_hom_jit(traced_params)
jax.block_until_ready(result)
t_jit_compile = time.time() - t0

# Benchmark: with JIT (2nd call = cached)
t0 = time.time()
result = compute_C_hom_jit(traced_params)
jax.block_until_ready(result)
t_jit_cached = time.time() - t0

C_hom = result.C_hom

# Extract properties
C11, C12, C44 = C_hom[0, 0], C_hom[0, 1], C_hom[3, 3]
E_eff = (C11 - C12) * (C11 + 2*C12) / (C11 + C12)
nu_eff = C12 / (C11 + C12)
G_eff = C44

print(f"Effective Young's modulus: {E_eff/1e9:.2f} GPa")
print(f"Effective Poisson's ratio: {nu_eff:.3f}")
print(f"Effective shear modulus: {G_eff/1e9:.2f} GPa")
print(f"Relative stiffness (E_eff/E_base): {E_eff/E_base:.3f}")

# Save results
output_dir = os.path.join(os.path.dirname(__file__), "data", "vtk")
os.makedirs(output_dir, exist_ok=True)
fe.utils.save_sol(mesh=mesh, sol_file=os.path.join(output_dir, "bcc_lattice_structure.vtu"),
                  point_infos=[("density", rho)])
flat.utils.visualize_stiffness_sphere(C_hom, output_file=os.path.join(output_dir, "bcc_stiffness_sphere.vtk"))
```

## Advanced Topics

### Custom Lattice Topologies

Define any lattice using node-edge graphs:

```python
# Body-centred cubic (BCC) lattice: every corner joined to the centre
nodes = np.array([
    [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],  # Bottom
    [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],  # Top
    [0.5, 0.5, 0.5]  # Center
])
edges = np.array([
    [0, 8], [1, 8], [2, 8], [3, 8],  # Bottom to center
    [4, 8], [5, 8], [6, 8], [7, 8],  # Top to center
])

lattice_func = flat.graph.create_lattice_function(nodes, edges, radius=0.1)
```

### 2D Homogenization

For 2D problems (plane stress/strain):

```python
mesh = fe.mesh.rectangle_mesh(Nx=32, Ny=32, domain_x=1.0, domain_y=1.0)
unitcell = MyUnitCell2D()  # Implement mesh_build() for 2D

# 2D periodic BCs (only x, y directions)
compute_C_hom = flat.solver.create_homogenization_solver(
    problem, bc, P, mesh, solver_options=solver_options, dim=2
)
# Returns 3×3 stiffness matrix (ε11, ε22, γ12)
```

## Summary

**Key concepts:**
- **`flat.unitcell.UnitCell`** - Abstract base for unit cell definition
- **`flat.graph`** - Node-edge graph → density field
- **`flat.pbc.periodic_bc_3D()`** - Automatic 3D periodic constraints
- **`flat.solver.create_homogenization_solver()`** - Computes $\mathbf{C}_{\text{hom}}$
- **`flat.utils.visualize_stiffness_sphere()`** - Directional stiffness visualization

**Workflow:**
1. Define `UnitCell` subclass with `mesh_build()`
2. Create lattice structure using `flat.graph`
3. Apply periodic BCs with `flat.pbc.periodic_bc_3D()`
4. Compute homogenized stiffness with `flat.solver`
5. Visualize results with `flat.utils`

## Further Reading

- [Periodic Boundary Conditions](periodic_boundary_conditions.md) - Detailed PBC tutorial
- `examples/advance/lattice_homogenization.py` - A working variant of the code above
- [API: flat.graph](../api/reference/feax/flat/graph.md) - Graph-based structure generation
- [API: flat.solver](../api/reference/feax/flat/solver.md) - Homogenization solvers
