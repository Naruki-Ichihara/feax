<div align="center">
<img src="assets/logo.svg" alt="logo" width=150></img>
</div>

# [FEAX](https://naruki-ichihara.github.io/feax/) 




### *Finite elements for simulation intelligence*

[**Documentation**](https://naruki-ichihara.github.io/feax/)
| [**Install guide**](https://naruki-ichihara.github.io/feax/getting-started/installation)
| [**API**](https://naruki-ichihara.github.io/feax/api/)
| [**Benchmark**](https://naruki-ichihara.github.io/feax/benchmarks/)

[![License](https://img.shields.io/badge/license-GPL%20v3-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![JAX](https://img.shields.io/badge/JAX-0.11%2B-green.svg)](https://github.com/google/jax) 
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25477766.svg)](https://doi.org/10.5281/zenodo.25477766)
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/Naruki-Ichihara/feax/main?labpath=notebooks%2Fquickstart.ipynb)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Naruki-Ichihara/feax/blob/main/notebooks/quickstart.ipynb)

**FEAX** (Finite Element Analysis with JAX) is a finite element engine for
[simulation intelligence](https://arxiv.org/abs/2112.03235): simulation that is called
from programs, differentiated, and run in batches, rather than driven one case at a time
from a script. In FEAX a finite element solve is a JAX function. Assembly, boundary
conditions and the linear or Newton solve compose into one compiled XLA program; the
gradient of the converged solution with respect to loads, materials, densities or
geometry parameters comes from the adjoint (implicit differentiation) of that solve; and
`jax.vmap` runs batches of loads or designs together. Optimizers, neural networks and
inference schemes written in JAX call it like any other function, which is what design
optimization, inverse problems, surrogate training and computational homogenization in
FEAX are built on.

## Try it in your browser

The [quickstart notebook](notebooks/quickstart.ipynb) runs in about a minute on a CPU,
with nothing to install. It solves a 2D cantilever, takes the gradient of its compliance
through the solver with `jax.grad`, solves 36 load directions at once with `jax.vmap`,
and uses the gradient in a small topology optimization.

[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/Naruki-Ichihara/feax/main?labpath=notebooks%2Fquickstart.ipynb)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Naruki-Ichihara/feax/blob/main/notebooks/quickstart.ipynb)

Binder can take a few minutes to start the first time it builds the environment.

## Install

```bash
pip install -U jax            # or "jax[cuda13]" for NVIDIA GPUs
pip install feax              # or "feax[cuda13]" for the cuDSS direct solver
```

Or run a ready-made container from the
[GitHub Container Registry](https://github.com/Naruki-Ichihara/feax/pkgs/container/feax),
for `linux/amd64` and `linux/arm64`:

```bash
docker run --rm -it -v "$PWD":/work ghcr.io/naruki-ichihara/feax:cpu python my_script.py
docker run --rm -it --gpus all -v "$PWD":/work ghcr.io/naruki-ichihara/feax:cuda13 python my_script.py
```

| Tag | For | Solvers |
|---|---|---|
| `cpu` | any machine | CHOLMOD / UMFPACK, SciPy, AMG |
| `cpu-full` | as `cpu` | plus meshing, I/O and the `gene` toolkits |
| `cuda13` | NVIDIA GPUs (CUDA 13 driver) | cuDSS direct solver, AMG |
| `cuda13-full` | as `cuda13` | plus meshing, I/O and the `gene` toolkits |

Every tag is also pinned to a release, e.g. `ghcr.io/naruki-ichihara/feax:1.2.1-cuda13`.
The [install guide](https://naruki-ichihara.github.io/feax/getting-started/installation)
covers extras, solvers and the images in full.

## Why FEAX?

- **A solve is a function.** `create_solver` composes assembly, Dirichlet conditions and
  the linear solve, or a Newton iteration traced as `jax.lax.while_loop`, into one jitted
  program. Mesh-sized arrays are traced arguments, not compiled-in constants, so large
  meshes compile once and stay small in memory.
- **Gradients by the adjoint.** Every solver returned by `create_solver`, including the
  reduced (periodic) and linear-buckling solvers, carries a custom VJP: the gradient is
  obtained from one adjoint solve at the converged state, exact to the tolerance of that
  solve, whatever the number of Newton iterations. Topology optimization, inverse
  problems and design optimization are then ordinary `jax.grad` calls.
- **Solvers.** Sparse direct on the GPU through [cuDSS](https://docs.nvidia.com/cuda/cudss/)
  (General / Symmetric / SPD detected automatically), matrix-free Krylov (CG / BiCGSTAB /
  GMRES), smoothed-aggregation algebraic multigrid as a preconditioner
  ([AMJax](https://github.com/vboussange/AMJax) + [PyAMG](https://github.com/pyamg/pyamg),
  `pip install feax[amg]`), host-side CHOLMOD / UMFPACK on the CPU, and on top of them
  Newton with line search, reduced solves with periodic constraints and free macroscopic
  strains, arc-length continuation through limit points, linear buckling and
  time-stepping pipelines.
- **Scale.** `fe.vmap` batches a solver over loads (one factorization, many right-hand
  sides) or over designs (a block-diagonal solve preconditioned by one shared
  factorization); narrow-band solves on implicit structured grids keep giga-cell
  domains at O(band) memory; one system splits over several GPUs, by cuDSS's multi-GPU
  mode (`CUDSSOptions(devices=...)`) or by slabs of the structured-grid multigrid.
- **Toolkits.** `gene` for topology optimization (an NLopt MMA driver with constraints
  and Heaviside continuation, density and Helmholtz filters, geometric length-scale
  constraints, adaptive remeshing), `flat` for periodic unit cells and computational
  homogenization, `mechanics` for cohesive zones, third-medium contact, Mindlin plates
  and laminates, layered solids and fibre orientation, and `experimental` for XFEM with
  cohesive zones, smoothed-strain tetrahedra, continuum damage mechanics and
  arc-length continuation from user-defined residuals.

Not everything is differentiable, and FEAX does not pretend otherwise: path-following
(arc-length continuation), the host-side AMG hierarchy rebuilds, adaptive remeshing and
the history-dependent laws of `feax.experimental.cdm` run as Python loops around
compiled kernels and are meant for forward simulation. Where a gradient is available, it
is the adjoint one described above.

## Quick Example

A 3D cantilever beam under a surface traction — solved, then differentiated. We
build it up block by block.

**1. Imports and a mesh.** A structured hex mesh of a 100×10×10 box, plus the
material constants.

```python
import feax as fe
import jax
import jax.numpy as np

mesh = fe.mesh.box_mesh((100, 10, 10), mesh_size=2)
E, nu = 70e3, 0.3
```

**2. Define the physics.** A `Problem` subclass declares the weak form through
pure callables: `get_tensor_map` returns the stress as a function of the
displacement gradient (the volume term), and `get_surface_maps` returns the
applied traction (the surface term). `traction_mag` is a *traced parameter*
supplied at solve time — that is what makes the load differentiable.

```python
class LinearElasticity(fe.problem.Problem):
    def get_tensor_map(self):
        def stress(u_grad, *args):
            mu = E / (2. * (1. + nu))
            lmbda = E * nu / ((1 + nu) * (1 - 2 * nu))
            eps = 0.5 * (u_grad + u_grad.T)
            return lmbda * np.trace(eps) * np.eye(self.dim) + 2 * mu * eps
        return stress

    def get_surface_maps(self):
        def surface_map(u, x, traction_mag):
            return np.array([0., 0., traction_mag])
        return [surface_map]
```

**3. Instantiate the problem.** Locator functions mark the boundary faces; the
traction is applied on the right face (`location_fns=[right]`), `vec=3` is the
number of solution components (3D displacement).

```python
left  = lambda point: np.isclose(point[0], 0.,   atol=1e-5)
right = lambda point: np.isclose(point[0], 100., atol=1e-5)

problem = LinearElasticity(mesh, vec=3, dim=3, location_fns=[right])
```

**4. Dirichlet boundary conditions.** Clamp the left face (all components zero).

```python
bc = fe.DirichletBC.from_specs(problem, [
    fe.DirichletBCSpec(location=left, component="all", value=0.)
])
```

**5. Traced parameters.** The runtime inputs you differentiate/`vmap` over —
here a uniform surface-traction magnitude. These flow in as the `traction_mag`
argument of the surface map above.

```python
traction = fe.TracedParams.create_uniform_surface_var(problem, 1e-3)
traced_params = fe.TracedParams(volume_vars=(), surface_vars=[(traction,)])
```

**6. Traced structure (recommended).** Collects the mesh-sized structural arrays
as traced leaves, so nothing mesh-sized is baked into the compiled program as a
constant — important for compile time and memory on large meshes.

```python
ts = fe.TracedStructure.from_problem(problem)
```

**7. Build the solver.** `create_solver` composes assembly + boundary conditions
+ linear solve into one differentiable function. With `DirectSolverOptions()` it
auto-selects cuDSS on GPU (sparse direct on CPU); swap in
`fe.KrylovSolverOptions()`, optionally with `preconditioner=fe.amg(...)`, to change
the linear solver with no other changes.

```python
solver = fe.create_solver(problem, bc,
    solver_options=fe.DirectSolverOptions(), linear=True,
    traced_params=traced_params, traced_structure=ts)
initial = fe.zero_like_initial_guess(problem, bc)
```

**8. Solve, then differentiate.** The solver is an ordinary JAX function. Call it
to get the solution; or build a scalar objective that runs the solve and hand
*that function* to `jax.grad`: the gradient comes from one adjoint solve behind the
forward solve (assembly, BCs and linear solve included).

```python
# Solve
sol = solver(traced_params, initial, traced_structure=ts)

# Build an objective on top of the solver, then differentiate it
def objective(params):
    u = solver(params, initial, traced_structure=ts)
    return np.sum(u ** 2)

grads = jax.grad(objective)(traced_params)
```

See [examples/](examples/) for more, including topology optimization. Installation and solver setup are covered in the [install guide](https://naruki-ichihara.github.io/feax/getting-started/installation).

## Releases

Each release on [GitHub](https://github.com/Naruki-Ichihara/feax/releases) is archived on
Zenodo with a DOI of its own.
[10.5281/zenodo.25477766](https://doi.org/10.5281/zenodo.25477766) always resolves to the
latest version. The 1.x releases so far are alpha: the core API has been in daily use for over
a year, but names and signatures may still change before a stable 1.x, and
`feax.experimental` carries no stability guarantee.

| Version | Date | DOI | Changes |
|---|---|---|---|
| [v1.2.0](https://github.com/Naruki-Ichihara/feax/releases/tag/v1.2.0) | 2026-12-25 | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25626479.svg)](https://doi.org/10.5281/zenodo.25626479) | cuDSS from prebuilt `feax-cudss` wheels (`feax[cuda13]`), mixed-mode (Benzeggagh-Kenane) cohesive law, `extra_state` for history variables; fixes for Dirichlet values given at solve time and for CHOLMOD on indefinite matrices |
| [v1.1.0](https://github.com/Naruki-Ichihara/feax/releases/tag/v1.1.0) | 2026-12-22 | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25522019.svg)](https://doi.org/10.5281/zenodo.25522019) | One direct solve on several GPUs (cuDSS MG mode), multi-GPU narrow-band multigrid, AMG improvements, a small core with optional extras, Tesseract updates; `feax.distributed` removed |
| [v1.0.1](https://github.com/Naruki-Ichihara/feax/releases/tag/v1.0.1) | 2026-12-21 | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25477952.svg)](https://doi.org/10.5281/zenodo.25477952) | Citation metadata (`CITATION.cff`); no code changes |
| [v1.0.0](https://github.com/Naruki-Ichihara/feax/releases/tag/v1.0.0) | 2026-12-21 | [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25477767.svg)](https://doi.org/10.5281/zenodo.25477767) | First alpha release: cuDSS / Krylov / AMG solvers, Newton, buckling and arc-length continuation, `fe.vmap`, the `gene` and `flat` toolkits, and the experimental XFEM, smoothed-strain and damage-mechanics modules |

## Citation

If you use FEAX, please cite the software (GitHub: *Cite this repository*, from
[`CITATION.cff`](CITATION.cff)):

```bibtex
@software{ichiharaFeax,
  title   = {FEAX: Finite Element Analysis with JAX},
  author  = {Ichihara, Naruki},
  version = {1.2.1},
  year    = {2027},
  doi     = {10.5281/zenodo.25477766},
  url     = {https://github.com/Naruki-Ichihara/feax},
  license = {GPL-3.0-or-later}
}
```

and the papers of the methods you use:

| Method | Used in | Reference |
|---|---|---|
| Composable transformations of NumPy programs (JAX) | everywhere | Bradbury et al., JAX (2018), [github.com/jax-ml/jax](https://github.com/jax-ml/jax) |
| Differentiable GPU finite elements in JAX (reference implementation) | `feax.problem`, `feax.assembler` | Xue et al., Comput. Phys. Commun. 291 (2023) 108802, [doi:10.1016/j.cpc.2023.108802](https://doi.org/10.1016/j.cpc.2023.108802) |
| Smoothed-aggregation algebraic multigrid | `feax.solvers.amg`, `fe.amg` | Vaněk, Mandel and Brezina, Computing 56 (1996) 179–196, [doi:10.1007/BF02238511](https://doi.org/10.1007/BF02238511); Bell et al., J. Open Source Softw. 8 (2023) 5495, [doi:10.21105/joss.05495](https://doi.org/10.21105/joss.05495) |
| Arc-length continuation | `feax.solvers.continuation` | Crisfield, Comput. Struct. 13 (1981) 55–62, [doi:10.1016/0045-7949(81)90108-5](https://doi.org/10.1016/0045-7949(81)90108-5) |
| Method of moving asymptotes and its globally convergent version | `feax.experimental.mma`, `feax.gene` | Svanberg, Int. J. Numer. Methods Eng. 24 (1987) 359–373, [doi:10.1002/nme.1620240207](https://doi.org/10.1002/nme.1620240207); Svanberg, SIAM J. Optim. 12 (2002) 555–573, [doi:10.1137/S1052623499362822](https://doi.org/10.1137/S1052623499362822) |
| Density filter and Heaviside projection | `feax.gene.filters` | Bourdin, Int. J. Numer. Methods Eng. 50 (2001) 2143–2158, [doi:10.1002/nme.116](https://doi.org/10.1002/nme.116); Wang, Lazarov and Sigmund, Struct. Multidiscip. Optim. 43 (2011) 767–784, [doi:10.1007/s00158-010-0602-y](https://doi.org/10.1007/s00158-010-0602-y) |
| Geometric minimum length-scale constraints | `feax.gene.length_scale` | Zhou et al., Comput. Methods Appl. Mech. Eng. 293 (2015) 266–282, [doi:10.1016/j.cma.2015.05.003](https://doi.org/10.1016/j.cma.2015.05.003) |
| Fiber orientation design with tensor field variables | `feax.mechanics.orientation` | Nomura et al., Compos. Part B 176 (2019) 107187, [doi:10.1016/j.compositesb.2019.107187](https://doi.org/10.1016/j.compositesb.2019.107187) |
| Third-medium contact with Hessian-based regularisation | `feax.mechanics.tmc` | Bluhm, Sigmund and Poulios, Comput. Mech. 67 (2021) 1099–1114, [doi:10.1007/s00466-021-01974-x](https://doi.org/10.1007/s00466-021-01974-x); Frederiksen, Sigmund and Poulios, Comput. Mech. 73 (2023) 967–981, [doi:10.1007/s00466-023-02396-7](https://doi.org/10.1007/s00466-023-02396-7) |
| Extended finite element method | `feax.experimental.xfem`, `feax.experimental.xfem_crack` | Moës, Dolbow and Belytschko, Int. J. Numer. Methods Eng. 46 (1999) 131–150, [doi:10.1002/(SICI)1097-0207(19990910)46:1<131::AID-NME726>3.0.CO;2-J](https://doi.org/10.1002/(SICI)1097-0207(19990910)46:1%3C131::AID-NME726%3E3.0.CO;2-J) |
| Edge-based smoothed finite elements | `feax.experimental.smoothed_strain` | Liu, Nguyen-Thoi and Lam, J. Sound Vib. 320 (2009) 1100–1130, [doi:10.1016/j.jsv.2008.08.027](https://doi.org/10.1016/j.jsv.2008.08.027) |
| Damage-plasticity of epoxy, crack band regularisation, logarithmic strain space | `feax.experimental.cdm` | Melro et al., Int. J. Solids Struct. 50 (2013) 1897–1905, [doi:10.1016/j.ijsolstr.2013.02.009](https://doi.org/10.1016/j.ijsolstr.2013.02.009); Bažant and Oh, Mater. Struct. 16 (1983) 155–177, [doi:10.1007/BF02486267](https://doi.org/10.1007/BF02486267); Miehe, Apel and Lambrecht, Comput. Methods Appl. Mech. Eng. 191 (2002) 5383–5425, [doi:10.1016/S0045-7825(02)00438-3](https://doi.org/10.1016/S0045-7825(02)00438-3) |
| Stripe patterns aligned with a line field | `feax.experimental.stripe` | Knöppel et al., ACM Trans. Graph. 34 (2015) 39, [doi:10.1145/2767000](https://doi.org/10.1145/2767000) |

<details>
<summary>BibTeX</summary>

```bibtex
@software{jax2018github,
  title   = {{JAX}: composable transformations of {P}ython+{N}um{P}y programs},
  author  = {Bradbury, James and Frostig, Roy and Hawkins, Peter and Johnson, Matthew James and Leary, Chris and Maclaurin, Dougal and Necula, George and Paszke, Adam and VanderPlas, Jake and Wanderman-Milne, Skye and Zhang, Qiao},
  url     = {http://github.com/jax-ml/jax},
  year    = {2018}
}

@article{xue2023jaxfem,
  title   = {{JAX-FEM}: A differentiable {GPU}-accelerated {3D} finite element solver for automatic inverse design and mechanistic data science},
  author  = {Xue, Tianju and Liao, Shuheng and Gan, Zhengtao and Park, Chanwook and Xie, Xiaoyu and Liu, Wing Kam and Cao, Jian},
  journal = {Computer Physics Communications},
  volume  = {291},
  pages   = {108802},
  year    = {2023},
  doi     = {10.1016/j.cpc.2023.108802}
}

@article{vanek1996smoothed,
  title   = {Algebraic multigrid by smoothed aggregation for second and fourth order elliptic problems},
  author  = {Van{\v{e}}k, Petr and Mandel, Jan and Brezina, Marian},
  journal = {Computing},
  volume  = {56},
  number  = {3},
  pages   = {179--196},
  year    = {1996},
  doi     = {10.1007/BF02238511}
}

@article{bell2023pyamg,
  title   = {{PyAMG}: Algebraic Multigrid Solvers in Python},
  author  = {Bell, Nathan and Olson, Luke N. and Schroder, Jacob and Southworth, Ben},
  journal = {Journal of Open Source Software},
  volume  = {8},
  number  = {87},
  pages   = {5495},
  year    = {2023},
  doi     = {10.21105/joss.05495}
}

@article{crisfield1981fast,
  title   = {A fast incremental/iterative solution procedure that handles ``snap-through''},
  author  = {Crisfield, M. A.},
  journal = {Computers \& Structures},
  volume  = {13},
  number  = {1--3},
  pages   = {55--62},
  year    = {1981},
  doi     = {10.1016/0045-7949(81)90108-5}
}

@article{svanberg1987mma,
  title   = {The method of moving asymptotes---a new method for structural optimization},
  author  = {Svanberg, Krister},
  journal = {International Journal for Numerical Methods in Engineering},
  volume  = {24},
  number  = {2},
  pages   = {359--373},
  year    = {1987},
  doi     = {10.1002/nme.1620240207}
}

@article{svanberg2002gcmma,
  title   = {A class of globally convergent optimization methods based on conservative convex separable approximations},
  author  = {Svanberg, Krister},
  journal = {SIAM Journal on Optimization},
  volume  = {12},
  number  = {2},
  pages   = {555--573},
  year    = {2002},
  doi     = {10.1137/S1052623499362822}
}

@article{bourdin2001filters,
  title   = {Filters in topology optimization},
  author  = {Bourdin, Blaise},
  journal = {International Journal for Numerical Methods in Engineering},
  volume  = {50},
  number  = {9},
  pages   = {2143--2158},
  year    = {2001},
  doi     = {10.1002/nme.116}
}

@article{wang2011projection,
  title   = {On projection methods, convergence and robust formulations in topology optimization},
  author  = {Wang, Fengwen and Lazarov, Boyan Stefanov and Sigmund, Ole},
  journal = {Structural and Multidisciplinary Optimization},
  volume  = {43},
  number  = {6},
  pages   = {767--784},
  year    = {2011},
  doi     = {10.1007/s00158-010-0602-y}
}

@article{zhou2015minimum,
  title   = {Minimum length scale in topology optimization by geometric constraints},
  author  = {Zhou, Mingdong and Lazarov, Boyan S. and Wang, Fengwen and Sigmund, Ole},
  journal = {Computer Methods in Applied Mechanics and Engineering},
  volume  = {293},
  pages   = {266--282},
  year    = {2015},
  doi     = {10.1016/j.cma.2015.05.003}
}

@article{nomura2019inverse,
  title   = {Inverse design of structure and fiber orientation by means of topology optimization with tensor field variables},
  author  = {Nomura, Tsuyoshi and Kawamoto, Atsushi and Kondoh, Tsuguo and Dede, Ercan M. and Lee, Jaewook and Song, Yuqing and Kikuchi, Noboru},
  journal = {Composites Part B: Engineering},
  volume  = {176},
  pages   = {107187},
  year    = {2019},
  doi     = {10.1016/j.compositesb.2019.107187}
}

@article{bluhm2021internal,
  title   = {Internal contact modeling for finite strain topology optimization},
  author  = {Bluhm, Gore Lukas and Sigmund, Ole and Poulios, Konstantinos},
  journal = {Computational Mechanics},
  volume  = {67},
  number  = {4},
  pages   = {1099--1114},
  year    = {2021},
  doi     = {10.1007/s00466-021-01974-x}
}

@article{frederiksen2023self,
  title   = {Topology optimization of self-contacting structures},
  author  = {Frederiksen, Andreas Henrik and Sigmund, Ole and Poulios, Konstantinos},
  journal = {Computational Mechanics},
  volume  = {73},
  number  = {4},
  pages   = {967--981},
  year    = {2023},
  doi     = {10.1007/s00466-023-02396-7}
}

@article{moes1999finite,
  title   = {A finite element method for crack growth without remeshing},
  author  = {Mo{\"e}s, Nicolas and Dolbow, John and Belytschko, Ted},
  journal = {International Journal for Numerical Methods in Engineering},
  volume  = {46},
  number  = {1},
  pages   = {131--150},
  year    = {1999},
  doi     = {10.1002/(SICI)1097-0207(19990910)46:1<131::AID-NME726>3.0.CO;2-J}
}

@article{liu2009esfem,
  title   = {An edge-based smoothed finite element method ({ES-FEM}) for static, free and forced vibration analyses of solids},
  author  = {Liu, G. R. and Nguyen-Thoi, T. and Lam, K. Y.},
  journal = {Journal of Sound and Vibration},
  volume  = {320},
  number  = {4--5},
  pages   = {1100--1130},
  year    = {2009},
  doi     = {10.1016/j.jsv.2008.08.027}
}

@article{melro2013micromechanical,
  title   = {Micromechanical analysis of polymer composites reinforced by unidirectional fibres: Part {I} -- Constitutive modelling},
  author  = {Melro, A. R. and Camanho, P. P. and Andrade Pires, F. M. and Pinho, S. T.},
  journal = {International Journal of Solids and Structures},
  volume  = {50},
  number  = {11--12},
  pages   = {1897--1905},
  year    = {2013},
  doi     = {10.1016/j.ijsolstr.2013.02.009}
}

@article{bazant1983crack,
  title   = {Crack band theory for fracture of concrete},
  author  = {Ba{\v{z}}ant, Zden{\v{e}}k P. and Oh, B. H.},
  journal = {Mat{\'e}riaux et Constructions},
  volume  = {16},
  number  = {3},
  pages   = {155--177},
  year    = {1983},
  doi     = {10.1007/BF02486267}
}

@article{miehe2002anisotropic,
  title   = {Anisotropic additive plasticity in the logarithmic strain space: modular kinematic formulation and implementation based on incremental minimization principles for standard materials},
  author  = {Miehe, C. and Apel, N. and Lambrecht, M.},
  journal = {Computer Methods in Applied Mechanics and Engineering},
  volume  = {191},
  number  = {47--48},
  pages   = {5383--5425},
  year    = {2002},
  doi     = {10.1016/S0045-7825(02)00438-3}
}

@article{knoppel2015stripe,
  title   = {Stripe patterns on surfaces},
  author  = {Kn{\"o}ppel, Felix and Crane, Keenan and Pinkall, Ulrich and Schr{\"o}der, Peter},
  journal = {ACM Transactions on Graphics},
  volume  = {34},
  number  = {4},
  pages   = {39:1--39:11},
  year    = {2015},
  doi     = {10.1145/2767000}
}
```

</details>

## License

FEAX is licensed under the GNU General Public License v3.0. See [LICENSE](LICENSE) for the full license text.

## Acknowledgments

FEAX builds upon the excellent work of:
- [JAX](https://github.com/google/jax) for automatic differentiation and compilation
- [JAX-FEM](https://github.com/deepmodeling/jax-fem) for inspiration and reference implementations. Parts of `feax/basis.py`, `feax/fe.py`, `feax/problem.py` and `feax/mesh.py` are adapted from JAX-FEM (Copyright (C) the JAX-FEM authors, GPL-3.0); each of these files says so in its header
- [Spineax](https://github.com/johnviljoen/spineax) (MIT), from which the cuDSS bindings in `feax-cudss` are derived
- [AMJax](https://github.com/vboussange/AMJax) and [PyAMG](https://github.com/pyamg/pyamg) for the algebraic multigrid (AMG) solver

---

