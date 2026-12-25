# feax-cudss

Prebuilt [cuDSS](https://developer.nvidia.com/cudss) sparse direct solves for JAX, packaged for [FEAX](https://github.com/Naruki-Ichihara/feax).

feax-cudss is a build of [spineax](https://github.com/johnviljoen/spineax) by John Viljoen, under another name so that it ships as a ready-made wheel and can sit next to an installed spineax. The sources in `feax_cudss/` and `tests/` are generated from spineax by `tools/sync_from_spineax.py`. Fixes belong in spineax first.

## Install

```bash
pip install feax-cudss
```

- Linux, x86_64 or aarch64, Python 3.12 or later.
- An NVIDIA GPU and a CUDA 13 JAX. feax-cudss does not install JAX's CUDA plugins itself, so an existing JAX, such as the one in an NVIDIA NGC container, is kept. On a plain machine, install `jax[cuda13]` first.
- cuDSS and cuSPARSE come from NVIDIA's pip wheels (`nvidia-cudss-cu13`, `nvidia-cusparse`). Nothing is compiled on your machine.

FEAX uses feax-cudss when it is installed and falls back to spineax otherwise.

## Use

The API is spineax's, under `feax_cudss.cudss`:

```python
from feax_cudss import cudss

token = cudss.analyze(values, offsets, columns, mtype_id="symmetric", mview_id="upper")
x = cudss.solve(cudss.factorize(token, values), b)
```

`devices=(0, 1)` factorizes and solves one system across several GPUs in cuDSS's multi-GPU (MG) mode. The factor cache holds `FEAX_CUDSS_FACTOR_CACHE` entries (default 8; `SPINEAX_FACTOR_CACHE` is read as a fallback).

## Differences from spineax

- Package `feax_cudss`, XLA FFI targets `feax_cudss_*`, and JAX primitive `feax_cudss_ffi`, so both packages can be loaded in one process.
- `jax>=0.8.0` instead of `jax[cuda13]` as the dependency, so installing it does not replace a container's JAX.
- Wheels for both x86_64 and aarch64.
- The cuDSS multi-GPU mode of [spineax#31](https://github.com/johnviljoen/spineax/pull/31), on top of [spineax#30](https://github.com/johnviljoen/spineax/pull/30).

## Build from source

```bash
pip install scikit-build-core nanobind "jax[cuda13]" "nvidia-cudss-cu13>=1.0" nvidia-cusparse
pip install --no-build-isolation .
```

## License

MIT, as spineax. See [LICENSE](LICENSE).
