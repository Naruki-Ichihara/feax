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
| `.[cuda13]` | cuDSS + cuSPARSE runtime, `equinox`, spineax build tools | cuDSS direct solver on CUDA 13 (see below) |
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

The `cholmod` and `umfpack` direct solvers wrap [scikit-sparse](https://github.com/scikit-sparse/scikit-sparse), which compiles against the SuiteSparse C library. Without it, `DirectSolverOptions()` (auto) falls back to JAX's `spsolve` on CPU or `cudss` on GPU — no functionality is lost for typical use.

To enable `cholmod` / `umfpack`, install the system library first, then the extra:

```bash
# Debian / Ubuntu
apt-get install -y libsuitesparse-dev
pip install "feax[sksparse]"
```

### cuDSS Direct Solver (CUDA 13)

For GPU use outside Docker, install JAX first, then the CUDA extra:

```bash
pip install -U "jax[cuda13]"
pip install "feax[cuda13]"
```

The extra brings the cuDSS and cuSPARSE runtime wheels and `equinox`; cuBLAS,
cuDNN and the CUDA runtime come with `jax[cuda13]` itself.

The cuDSS direct solver also needs the `spineax` package. Install it **after**
feax and with `--no-deps`, so it does not pull in (and reinstall) `jax[cuda13]`
/ NumPy over the versions your environment already has:

```bash
pip install --no-deps lineax spineax
```

`lineax` is spineax's only pure-Python dependency not already provided by
`feax[cuda13]`. Installing spineax *without* `--no-deps` reinstalls `jax[cuda13]`
and upgrades NumPy, which breaks any environment that must keep its existing
JAX (e.g. Docker's NVCR base).

> **Note:** The official PyPI release ships an **x86_64-only** wheel. On other
> architectures (e.g. `aarch64` / GB10), build from source instead (still
> `--no-deps`; the build tools are part of `feax[cuda13]`):
>
> ```bash
> pip install --no-deps lineax
> pip install --no-build-isolation --no-deps git+https://github.com/johnviljoen/spineax.git
> ```
>
> The Docker image does this automatically (official wheel on x86_64, source
> build on other arches).
>
> For cuDSS's multi-GPU mode (`CUDSSOptions(devices=...)`), build spineax from
> `git+https://github.com/Naruki-Ichihara/spineax.git` the same way; see
> [Scale: one direct solve on several GPUs](../examples/multi_gpu_direct.md).

## Docker

FEAX provides a Dockerfile based on NVIDIA's JAX image (`nvcr.io/nvidia/jax:26.08-py3`, JAX 0.11 / CUDA 13), which includes JAX pre-compiled for CUDA 13. JAX is **not** reinstalled during the build: the image's `jax` / `jaxlib` versions are pinned through `PIP_CONSTRAINT=/etc/pip-constraints-jax.txt`, which also stays active inside the container.

> **Note:** Inside the container, a `pip install` whose dependencies require a different JAX fails with `ResolutionImpossible` instead of replacing the base JAX (a PyPI `jax`/`jaxlib` over the NVCR build breaks the CUDA plugin with `PJRT_FFI_UserData_Add_Args size` errors). Install such packages with `--no-deps`.

### Build Arguments

| Argument | Default | Description |
|---|---|---|
| `INSTALL_DOCS` | `false` | Install Node.js 20 + pydoc-markdown + Docusaurus dependencies |

### Build Docker Image

Standard build:

```bash
git clone https://github.com/Naruki-Ichihara/feax.git
cd feax
docker build -t feax:latest .
```

Build with Docusaurus support (for docs development):

```bash
docker build --build-arg INSTALL_DOCS=true -t feax:latest .
```

### Run Container

```bash
docker run --gpus all -it feax:latest
```

### Docker Compose (Recommended)

For development with persistent volumes and GPU support:

```bash
cd feax
docker-compose up -d
docker exec -it feax bash
```

The docker-compose configuration includes:
- GPU support (`deploy.resources.reservations.devices`)
- Volume mounting for development (`./:/workspace`)
- WSL2 display support (for GUI applications like gmsh)
- Shared memory configuration (`shm_size: 4gb`)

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
```

Expected output (versions will differ):
```
JAX version: 0.11.x
FEAX version: 1.0.1
JAX devices: [CpuDevice(id=0)] or [CudaDevice(id=0)]
JAX 64-bit enabled: True
```

## Next Steps

- Try the [Basic Tutorial](../basic/index.md) to get started
- Check out [example scripts](https://github.com/Naruki-Ichihara/feax/tree/main/examples)
- Read the [API documentation](../api/index.md)
