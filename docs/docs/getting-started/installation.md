# Installation

This guide provides detailed instructions for installing FEAX and its dependencies.

## JAX

FEAX is built on JAX, and JAX is the one dependency it does **not** install for you: the right build depends on your hardware (CPU-only, CUDA 13, or the JAX shipped inside an NVIDIA container, which a PyPI `jax` would silently replace). Install JAX first, then FEAX. FEAX is developed and tested against JAX 0.11 and later.

### CPU-only Installation

For CPU-only usage (Linux/macOS/Windows):

```bash
pip install -U jax
```

This is sufficient for learning and small-scale problems.

### NVIDIA GPU (CUDA 13)

FEAX supports CUDA 13 only. For an NVIDIA GPU:

```bash
pip install -U "jax[cuda13]"
```

Then install FEAX with the `cuda13` extra for the cuDSS direct solver (see
[cuDSS Direct Solver](#cudss-direct-solver-cuda-13) below). Inside an NVIDIA
NVCR JAX container, JAX is already there: skip this step and install
`feax[cuda13]` directly.

For more details, see the [official JAX installation guide](https://jax.readthedocs.io/en/latest/installation.html).

## PyPI

### Install FEAX

Once JAX is installed, install FEAX using pip:

```bash
pip install feax
```

The core is deliberately small. It installs only:
- `numpy`, `scipy` - Numerical computing
- `fenics-basix` - Finite element basis functions

That is enough for `box_mesh`, the structured grids, every problem class, the
Newton and Krylov solvers, the built-in direct solvers (`spsolve` on CPU) and
the adjoint. Everything else is an extra, imported lazily: a missing extra
fails at the call that needs it with an `ImportError` naming the extra to
install, never at `import feax`.

### Optional Extras

```bash
pip install "feax[amg,mesh,io]"      # pick what you need
pip install "feax[all]"              # every extra that installs from wheels everywhere
```

| Extra | Contents | Enables |
|---|---|---|
| `.[asd]` | `asdex` (pulls in `numba`) | `feax.asd` sparse automatic differentiation: reduced / periodic solvers with a preconditioner, assembled extra residuals, `feax.flat`, `feax.experimental.smoothed_strain` |
| `.[amg]` | `amjax` + `pyamg` | Algebraic multigrid preconditioner (`fe.amg` / `fe.AMGOptions`) |
| `.[sksparse]` | `scikit-sparse` | Host-side CHOLMOD / UMFPACK direct solvers (needs SuiteSparse, see below) |
| `.[matfree]` | `matfree` | Matrix-free eigensolver utilities (linear buckling) |
| `.[cuda13]` | `feax-cudss` (with the cuDSS + cuSPARSE runtime) | cuDSS direct solver on CUDA 13 (see below) |
| `.[mesh]` | `tetgen` + `pyvista` | `sphere_mesh` / `cylinder_mesh` (curved geometry) |
| `.[gmsh]` | `gmsh` | `feax.gene` adaptive remeshing and SDF / density → volume-mesh extraction |
| `.[io]` | `pyvista` + `h5py` + `matplotlib` | VTK output, `XDMFWriter`, the profiler's convergence plots |
| `.[gene]` | `nlopt` + `optax` | `feax.gene` topology optimization: the MMA driver and the MDMM utilities |
| `.[all]` | every extra above except `cuda13` and `sksparse` | Everything that installs from wheels on any machine |
| `.[dev]` | pytest, black, ruff, mypy | Development and testing |
| `.[docs]` | `pydoc-markdown` | Generating the API reference for the Docusaurus site |

`cuda13` and `sksparse` are left out of `all` because they need something the
machine may not have (a CUDA 13 driver, the SuiteSparse C library). Add them
explicitly when it does.

### Install from Source

To get the latest development version:

```bash
pip install git+https://github.com/Naruki-Ichihara/feax.git@main
```

For development with editable install:

```bash
git clone https://github.com/Naruki-Ichihara/feax.git
cd feax
pip install -e ".[all,dev]"
```

### scikit-sparse (Optional)

The `cholmod` and `umfpack` direct solvers wrap [scikit-sparse](https://github.com/scikit-sparse/scikit-sparse), which compiles against the SuiteSparse C library. Without it, `DirectSolverOptions()` (auto) falls back to SciPy's `spsolve` (through a host callback) on CPU or `cudss` on GPU — no functionality is lost for typical use.

To enable `cholmod` / `umfpack`, install the system library first, then the extra:

```bash
# Debian / Ubuntu
apt-get install -y libsuitesparse-dev
pip install "feax[sksparse]"
```

### cuDSS Direct Solver (CUDA 13)

For GPU use outside Docker, install JAX first, then the CUDA extra:

```bash
pip install -U "jax[cuda13]"   # skip inside an NVCR JAX container
pip install "feax[cuda13]"
```

The extra installs [`feax-cudss`](https://pypi.org/project/feax-cudss/), prebuilt
wheels of FEAX's cuDSS bindings for `x86_64` and `aarch64` (nothing is compiled),
together with the cuDSS and cuSPARSE runtime wheels; cuBLAS, cuDNN and the CUDA
runtime come with `jax[cuda13]` itself. `feax-cudss` requires only `jax>=0.8.0`,
so it keeps the JAX already installed, including the one in NVIDIA's NVCR JAX
containers. The wheels need Python 3.12 or newer. `feax-cudss` also provides
cuDSS's multi-GPU mode (`CUDSSOptions(devices=...)`; see
[Scale: one direct solve on several GPUs](../examples/multi_gpu_direct.md)).

`feax-cudss` is derived from [spineax](https://github.com/johnviljoen/spineax)
(MIT). If spineax is installed instead, FEAX uses it as a fallback.

Check that the bindings load on the GPU:

```bash
python -c "import feax_cudss.cudss, jax; print(jax.default_backend())"   # gpu
```

> **Upgrading from FEAX 1.1 or earlier:** the spineax build steps are no longer
> needed. `pip install -U "feax[cuda13]"` installs `feax-cudss`, which FEAX prefers
> over an installed spineax; `pip uninstall spineax` is optional.

## Docker

Prebuilt images are published on the GitHub Container Registry as
[`ghcr.io/naruki-ichihara/feax`](https://github.com/Naruki-Ichihara/feax/pkgs/container/feax), for
`linux/amd64` and `linux/arm64`:

| Tag | JAX | Solvers | Also includes |
|---|---|---|---|
| `cpu` | CPU | CHOLMOD / UMFPACK (scikit-sparse), SciPy, AMG | |
| `cpu-full` | CPU | as `cpu` | meshing, I/O and the gene toolkits (tetgen, pyvista, h5py, matplotlib, nlopt, optax; gmsh on amd64) |
| `cuda13` | CUDA 13 | cuDSS (feax-cudss), AMG | |
| `cuda13-full` | CUDA 13 | as `cuda13` | as `cpu-full` |

Each tag also exists pinned to a release, e.g. `ghcr.io/naruki-ichihara/feax:1.2.0-cuda13`.
The images are built from `docker/Dockerfile` on `python:3.12-slim`. Every CUDA
library comes from pip wheels, so the host needs only the NVIDIA driver and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
`.github/workflows/docker-image.yml` builds, smoke-tests and publishes them on
every version tag.

```bash
# CPU
docker run --rm -it -v "$PWD":/work ghcr.io/naruki-ichihara/feax:cpu python my_script.py

# GPU
docker run --rm -it --gpus all -v "$PWD":/work ghcr.io/naruki-ichihara/feax:cuda13 python my_script.py
```

The working directory inside the container is `/work`. Each image carries a smoke
test, a small cantilever solved with every solver the image ships:

```bash
docker run --rm --gpus all ghcr.io/naruki-ichihara/feax:cuda13 python /opt/feax/smoke.py cuda13
```

### Build the images yourself

```bash
git clone https://github.com/Naruki-Ichihara/feax.git
cd feax
docker build -f docker/Dockerfile --build-arg VARIANT=cuda13 -t feax:cuda13 .
```

| Build argument | Default | Description |
|---|---|---|
| `VARIANT` | `cpu` | `cpu` or `cuda13` |
| `FULL` | `0` | `1` adds the meshing, I/O and gene toolkits |
| `JAX_VERSION` | `0.12.2` | JAX version installed in the image |

`docker/build.sh` builds and smoke-tests every flavor for the machine it runs on
(`docker/build.sh cpu cuda13` for just those two).

## Docs Development

To develop the documentation site locally, Node.js 20+ and pydoc-markdown are required.

### Install Dependencies

```bash
# Node.js 20
curl -fsSL https://deb.nodesource.com/setup_20.x | bash -
apt-get install -y nodejs

# pydoc-markdown (API doc generator)
pip install pydoc-markdown

# Docusaurus + npm packages
cd docs
npm install
```

### Start Dev Server

Use the provided script to generate API docs and start the server in one step:

```bash
./docs/dev.sh
```

Or manually:

```bash
cd docs
npm run api:generate   # Generate API reference from Python source
npm run start          # Start dev server at http://localhost:3000
```

### Build for Production

```bash
cd docs
npm run build
```

## Verification

After installation, verify your setup:

```python
import jax
import feax
import jax.numpy as np

print(f"JAX version: {jax.__version__}")
print(f"FEAX version: {feax.__version__}")
print(f"JAX devices: {jax.devices()}")
print(f"JAX 64-bit enabled: {jax.config.jax_enable_x64}")

import importlib.util
print(f"cuDSS bindings: {importlib.util.find_spec('feax_cudss') is not None}")
```

Expected output (versions will differ):
```
JAX version: 0.11.x
FEAX version: 1.2.0
JAX devices: [CpuDevice(id=0)] or [CudaDevice(id=0)]
JAX 64-bit enabled: True
cuDSS bindings: True   (False without the cuda13 extra)
```

## Next Steps

- Try the [Basic Tutorial](../basic/index.md) to get started
- Check out [example scripts](https://github.com/Naruki-Ichihara/feax/tree/main/examples)
- Read the [API documentation](../api/index.md)
