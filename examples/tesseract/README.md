# feax as a Tesseract

A [Tesseract](https://github.com/pasteurlabs/tesseract-core) packages a solver
behind a fixed interface — `apply` for the forward solve,
`vector_jacobian_product` and `jacobian_vector_product` for its derivatives,
`abstract_eval` for the shapes of its outputs — so that other code can call and
differentiate it without sharing its environment. feax solvers are JAX
functions that `jax.jit`, `jax.vjp` and `jax.jvp` go through, so wrapping one
takes no change to feax. With those endpoints the Tesseract is also a JAX
primitive to its callers through
[Tesseract-JAX](https://github.com/pasteurlabs/tesseract-jax) (below).

`linear_elasticity/` is a template: linear elasticity on a HEX8 mesh that is
given as data.

| File | Content |
|---|---|
| `tesseract_api.py` | Schemas, the feax problem, the caching, the endpoints |
| `tesseract_config.yaml` | Image name and build settings (CPU image) |
| `tesseract_requirements.txt` | `jax`, `feax` |

Inputs: node coordinates, cells, a Young's modulus per cell, Poisson's ratio,
a per-node Dirichlet group with one prescribed displacement per group, and a
per-node traction group with one traction vector per group. Outputs: nodal
displacement and compliance. Derivatives are available with respect to the
Young's moduli and the tractions.

## Try it without a container

```bash
pip install "tesseract-core[runtime]"
pytest tests/test_tesseract_template.py
```

```python
from tesseract_core import Tesseract

t = Tesseract.from_tesseract_api("examples/tesseract/linear_elasticity/tesseract_api.py")
out = t.apply(inputs)                                   # {"displacement": ..., "compliance": ...}
grad = t.vector_jacobian_product(
    inputs, ["youngs_modulus"], ["compliance"], {"compliance": 1.0})
```

`tests/test_tesseract_template.py` builds such `inputs` for a cantilever.

## Use it from JAX with Tesseract-JAX

[Tesseract-JAX](https://github.com/pasteurlabs/tesseract-jax) turns a Tesseract
into a JAX primitive: `apply_tesseract(tesseract, inputs)` is traceable, so a
JAX program can `jit`, `grad`, `jvp` and `vmap` through the feax solve without
importing feax. The Tesseract runs in its own process; here on the same
interpreter, so it uses the environment (and the GPU) feax is installed in:

```bash
pip install tesseract-jax "tesseract-core[runtime]"
pytest tests/test_tesseract_jax.py
```

```python
import sys
import jax
from tesseract_core import Tesseract
from tesseract_jax import apply_tesseract

with Tesseract.from_source("examples/tesseract/linear_elasticity/tesseract_api.py",
                           python_executable=sys.executable) as t:
    def compliance(E):
        return apply_tesseract(t, {**inputs, "youngs_modulus": E})["compliance"]

    c = jax.jit(compliance)(E)
    dc_dE = jax.grad(compliance)(E)                     # vector_jacobian_product
    _, dc = jax.jvp(compliance, (E,), (v,))             # jacobian_vector_product
    batch = jax.vmap(lambda E_: apply_tesseract(t, {**inputs, "youngs_modulus": E_},
                                                vmap_method="sequential")["compliance"])(Es)
```

`Tesseract.from_image(...)` (a built container) and `Tesseract.from_url(...)`
(a Tesseract served elsewhere) work the same way. Without `python_executable`,
`from_source` builds a virtual environment from `tesseract_config.yaml` with
`uv`, which installs feax and JAX from PyPI (CPU).

Two things to know:

- **Not in-process.** `Tesseract.from_tesseract_api(...)` runs the endpoints
  inside the caller's JAX program (FFI callbacks). The endpoints run JAX
  themselves, and JAX inside JAX can deadlock, so serve the Tesseract in its
  own process as above.
- **`vmap` needs a method.** `vmap_method="sequential"` calls the Tesseract
  once per batch element and works with this schema as it is. The batched
  methods (`expand_dims`, `broadcast_all`) need a leading batch dimension in
  the schema; a batch of designs on one mesh is better served by
  `feax.vmap` inside the Tesseract.

On a GPU, `gpu_transport="cuda_ipc"` hands device arrays between the JAX
program and the served Tesseract without a host copy (experimental in
tesseract-core).

## Build the image

```bash
tesseract build examples/tesseract/linear_elasticity
```

The configuration builds a CPU image from PyPI. For the cuDSS direct solver on
a GPU, base the image on the NVCR JAX image and follow feax's `Dockerfile`:
pin the base image's JAX, install feax with `--no-deps`, and build spineax
from source.

## What a call costs when the mesh changes

The mesh is an input, and nothing mesh-sized is compiled into the program: the
structural arrays enter as a `fe.TracedStructure` and the constrained dofs as
a `fe.DirichletBC`, both arguments of the jitted functions.

| Mesh of this call | Host-side setup (`fe.Problem`) | Compilation |
|---|---|---|
| The same as in the previous call | no | no |
| Other coordinates, or other nodes fixed / loaded, same sizes | yes | no |
| Other connectivity or node numbering, same sizes | yes | no on the CPU; yes with cuDSS |
| Other sizes | yes | yes |

"Same sizes" means the same number of nodes, cells, constrained nodes and
loaded faces per group. To serve meshes of different sizes with one compiled
program, pad them to a common size.

With cuDSS, a solver is bound to the sparsity pattern it was created with: a
mesh with another pattern returns NaN without an error if it is passed to
that solver. The template therefore keys its compiled programs on the pattern
as well when cuDSS is in use.

## Adapting the template

Change `InputSchema` / `OutputSchema`, the `Problem` subclass and the
`forward` function in `_compile`. The caching in `_solver_for` does not depend
on the physics.
