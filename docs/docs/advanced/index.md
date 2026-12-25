# Advanced Tutorials

This section covers advanced topics in FEAX for specialized applications.

## Available Tutorials

- **[Periodic Boundary Conditions](periodic_boundary_conditions.md)** - Learn how to apply periodic boundary conditions using prolongation matrices for unit cell analysis, homogenization problems, and repeating structures.
- **[Potential Flow: a Pure-Neumann Problem](potential_flow.md)** - Flow past a cylinder with flux on every boundary: `nullspace="constant"` fixes the free constant of the potential, and the potential and the surface pressure coefficient converge to the exact solution.
- **[Lattice Structure Homogenization](lattice_homogenization.md)** - Computational homogenization of lattice structures using FEAX's `flat` toolkit with graph-based structure definition and periodic boundary conditions.
- **[Adaptive Topology Optimization](adaptive_topology_optimization.md)** - 3D topology optimization with Gmsh adaptive remeshing, Heaviside continuation, and gradient-based mesh refinement.
- **[Cohesive Fracture with Matrix-Free Newton Solver](cohesive_fracture.md)** - Quasi-static fracture simulation using the matrix-free Newton solver and cohesive zone model with energy-based formulation and automatic differentiation.
- **[Third Medium Contact](third_medium_contact.md)** - Frictionless contact via the third-medium method with HuHu-LuLu biharmonic regularization, incremental loading, and non-symmetric BC elimination.
- **[Cahn-Hilliard Phase Separation](cahn_hilliard.md)** - Transient spinodal decomposition using mixed formulation, backward Euler time integration, and the `ImplicitPipeline` time-stepping interface.
- **[Laminated Plates (Shell)](laminated_plates.md)** - First-order shear-deformation (Mindlin) plates and classical lamination theory with `feax.mechanics.shell`: lamina/laminate stiffness, thermal `(N_T, M_T)` resultants, von Kármán nonlinearity, and a load-stepped thermal-warping example.
- **[Differentiable Linear Buckling](linear_buckling.md)** - Eigenvalue buckling analysis with `fe.create_linear_buckling_solver`: shift-invert backends (`"sparse"` ARPACK default, `"dense"`, `"matfree"`, GPU `"cudss"`), analytic eigenvalue sensitivities, and end-to-end design gradients.
- **[Arc-Length Continuation](arc_length.md)** - Following an equilibrium path through limit points with `fe.create_arclength_solver`: Crisfield's spherical constraint with Ramm's normal-plane fallback, the indefinite tangent past the peak (cuDSS LDLᵀ or GMRES), adaptive step control, and a snap-back bar checked against its exact path.
- **[Narrow-Band & Giga-Voxel Topology Optimization](narrowband_topology_optimization.md)** - Implicit `StructuredGrid` domains, `SparseDesign` storage, `NarrowBand` sub-mesh solves, the matrix-free `NarrowBandCMG` geometric multigrid, and the moving-band OC + multires drivers that scale SIMP compliance to giga-voxel resolutions.
- **[Automatic Sparse Differentiation (feax.asd)](sparse_ad.md)** - Coloring-based sparse Jacobians/Hessians, CSR pattern algebra, and the assembled solver paths they unlock: direct factorization with `extra_residual_fn` couplings and assembled `PᵀJP` (direct/AMG) for periodic problems.
- **[Batched Solves: feax.vmap](batched_solves.md)** - Batch a linear solver over load cases or designs with `fe.vmap`: automatic rhs/lhs detection, one factorization for many right-hand sides, batched CG with a shared factorization (`fe.shared_factor`) for many stiffness matrices, `chunk=` / `share=` grouping, reusable factorizations (`factorize` / `factors=`), per-case iteration counts, and gradients.
