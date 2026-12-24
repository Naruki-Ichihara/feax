# syntax=docker/dockerfile:1.7
# FEAX runtime images, one Dockerfile for every variant:
#
#   VARIANT=cpu     JAX on CPU + the CPU solvers (CHOLMOD / UMFPACK via scikit-sparse,
#                   SciPy spsolve, pyamg / amjax AMG); no CUDA libraries.
#   VARIANT=cuda13  JAX on CUDA 13 + cuDSS through spineax (built from the fork
#                   github.com/Naruki-Ichihara/spineax) + AMG; no SuiteSparse.
#   FULL=1          adds meshing, I/O and the gene toolkits (tetgen, pyvista, h5py,
#                   matplotlib, nlopt, optax; gmsh on amd64, which is the only
#                   platform gmsh publishes wheels for).
#
# Build from the repository root:
#   docker build -f docker/Dockerfile --build-arg VARIANT=cuda13 -t feax:cuda13 .
# The CUDA image needs the NVIDIA Container Toolkit at run time (docker run --gpus all);
# the driver comes from the host, every CUDA library from pip wheels in the image.

ARG PYTHON=3.12

# ---------------------------------------------------------------- build stage
FROM python:${PYTHON}-trixie AS build
ARG VARIANT=cpu
ARG FULL=0
ARG JAX_VERSION=0.12.2
ARG SPINEAX_REF=main
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential cmake ninja-build git libsuitesparse-dev \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir --upgrade pip wheel
WORKDIR /src
COPY pyproject.toml README.md LICENSE ./
COPY feax ./feax
# FEAX itself, from this checkout (so the image matches the commit it was built from).
RUN pip wheel --no-deps -w /wheels .
# Packages without a wheel for every platform: pip builds them here, or simply
# downloads the wheel where one exists (pyamg on amd64).
RUN pip wheel --no-deps -w /wheels "pyamg>=5"
RUN if [ "$VARIANT" = "cpu" ]; then pip wheel --no-deps -w /wheels scikit-sparse; fi
# spineax: a C++/nanobind extension against cuDSS, compiled with the CUDA headers
# from the pip wheels (no CUDA toolkit needed). --no-deps: it declares jax[cuda13].
RUN if [ "$VARIANT" = "cuda13" ]; then \
        pip install --no-cache-dir "jax[cuda13]==${JAX_VERSION}" "nvidia-cudss-cu13>=1.0.0,<2" \
            nvidia-cusparse nvidia-cuda-cccl "scikit-build-core>=0.5" nanobind ninja && \
        pip wheel --no-build-isolation --no-deps -w /wheels \
            "git+https://github.com/Naruki-Ichihara/spineax.git@${SPINEAX_REF}"; \
    fi
# The shared libraries the compiled wheels link against, as Debian package names,
# so the runtime stage installs exactly those (and not the -dev headers).
# ldd prints /lib/... paths, but on merged-/usr Debian dpkg knows the files as
# /usr/lib/..., so resolve each one first; a system library no package owns is an
# error. (Libraries from pip wheels, under /usr/local, come with the wheels.)
RUN set -eu; mkdir -p /x && cd /x && for w in /wheels/*.whl; do python -m zipfile -e "$w" .; done; \
    find /x -name "*.so" -exec ldd {} \; | awk '/=> \/(usr\/)?lib\// {print $3}' | sort -u > /x/libs.txt; \
    : > /x/debs.txt; \
    while read -r lib; do \
        pkg="$(dpkg -S "$(readlink -f "$lib")" 2>/dev/null | cut -d: -f1 | head -n1)" \
            || true; \
        if [ -z "$pkg" ]; then echo "no Debian package owns $lib" >&2; exit 1; fi; \
        echo "$pkg" >> /x/debs.txt; \
    done < /x/libs.txt; \
    sort -u /x/debs.txt | grep -vE '^(libc6|libgcc-s1|libstdc\+\+6)$' > /wheels/runtime-debs.txt || true; \
    echo "runtime packages:"; cat /wheels/runtime-debs.txt

# -------------------------------------------------------------- runtime stage
FROM python:${PYTHON}-slim-trixie
ARG VARIANT=cpu
ARG FULL=0
ARG JAX_VERSION=0.12.2
LABEL org.opencontainers.image.source="https://github.com/Naruki-Ichihara/feax" \
      org.opencontainers.image.description="FEAX: GPU finite elements in JAX (${VARIANT})" \
      org.opencontainers.image.licenses="GPL-3.0-or-later"
RUN --mount=type=bind,from=build,source=/wheels,target=/wheels \
    set -eux; \
    apt-get update; \
    pkgs="$(cat /wheels/runtime-debs.txt)"; \
    if [ "$FULL" = "1" ]; then pkgs="$pkgs libgl1 libglib2.0-0 libxrender1 libxcursor1 libxft2 libxinerama1"; fi; \
    if [ -n "$pkgs" ]; then apt-get install -y --no-install-recommends $pkgs; fi; \
    rm -rf /var/lib/apt/lists/*; \
    extras="asd,amg,matfree"; \
    if [ "$VARIANT" = "cpu" ]; then jax="jax==${JAX_VERSION}"; extras="$extras,sksparse"; \
    else jax="jax[cuda13]==${JAX_VERSION}"; fi; \
    if [ "$FULL" = "1" ]; then extras="$extras,mesh,io,gene"; fi; \
    feax_whl="$(ls /wheels/feax-*.whl)"; \
    pip install --no-cache-dir "$jax" "feax[${extras}] @ file://${feax_whl}" \
        /wheels/pyamg-*.whl $(ls /wheels/scikit_sparse-*.whl /wheels/spineax-*.whl 2>/dev/null); \
    if [ "$VARIANT" = "cuda13" ]; then \
        # cuDNN stays although FEAX never calls it: the JAX CUDA plugin refuses to
        # start without it (unless JAX_SKIP_CUDA_CONSTRAINTS_CHECK is set).
        pip install --no-cache-dir "nvidia-cudss-cu13>=1.0.0,<2" nvidia-cusparse lineax equinox; \
    fi; \
    if [ "$FULL" = "1" ] && [ "$(uname -m)" = "x86_64" ]; then pip install --no-cache-dir gmsh; fi; \
    python -c "import feax; print('feax', feax.__version__)"
COPY docker/smoke.py /opt/feax/smoke.py
ENV FEAX_IMAGE_VARIANT=${VARIANT}
WORKDIR /work
CMD ["python"]
