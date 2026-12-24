#!/usr/bin/env bash
# Build, test and (optionally) publish the FEAX images from docker/Dockerfile.
#
#   docker/build.sh                      build + smoke-test every flavor for this machine
#   docker/build.sh cpu cuda13-full      only these flavors
#   docker/build.sh --push               then build amd64 + arm64 and push
#                                        ghcr.io/naruki-ichihara/feax:<version>-<flavor> and :<flavor>
#                                        (IMAGE=<registry>/<name> to push elsewhere)
#
# Flavors: cpu, cpu-full, cuda13, cuda13-full.  Run from anywhere in the repository.
# Needs Docker with buildx; --push needs `docker login ghcr.io` (a token with write:packages) and, for the platform this
# machine is not, QEMU binfmt (docker run --privileged --rm tonistiigi/binfmt --install all).
# The CUDA smoke test solves with cuDSS when the machine has a GPU (--gpus all),
# otherwise it only checks that the CUDA solver stack is installed.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

PUSH=0; FLAVORS=()
for a in "$@"; do
  case "$a" in
    --push) PUSH=1 ;;
    cpu|cpu-full|cuda13|cuda13-full) FLAVORS+=("$a") ;;
    *) echo "unknown argument: $a" >&2; exit 2 ;;
  esac
done
[ ${#FLAVORS[@]} -eq 0 ] && FLAVORS=(cpu cpu-full cuda13 cuda13-full)
VERSION=$(python3 -c "import tomllib; print(tomllib.load(open('pyproject.toml','rb'))['project']['version'])")
PLATFORMS=${PLATFORMS:-linux/amd64,linux/arm64}
IMAGE=${IMAGE:-ghcr.io/naruki-ichihara/feax}
GPU_FLAG=""; command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1 && GPU_FLAG="--gpus all"

if [ "$PUSH" = 1 ]; then
  if [ -n "$(git status --porcelain -- feax pyproject.toml docker)" ]; then
    echo "feax/, pyproject.toml or docker/ has uncommitted changes; commit before publishing" >&2; exit 1
  fi
  docker buildx inspect feax-multi >/dev/null 2>&1 || docker buildx create --name feax-multi --driver docker-container >/dev/null
fi

for f in "${FLAVORS[@]}"; do
  variant=${f%-full}; full=0; [ "$f" != "$variant" ] && full=1
  args=(-f docker/Dockerfile --build-arg VARIANT="$variant" --build-arg FULL="$full")
  echo "== $f: build for this machine and test"
  docker buildx build "${args[@]}" --load -t "feax:$VERSION-$f" .
  docker run --rm $GPU_FLAG "feax:$VERSION-$f" python /opt/feax/smoke.py "$variant"
  docker image ls "feax:$VERSION-$f" --format '   size: {{.Size}}'
  if [ "$PUSH" = 1 ]; then
    echo "== $f: build $PLATFORMS and push"
    docker buildx build --builder feax-multi "${args[@]}" --platform "$PLATFORMS" --push \
      -t "$IMAGE:$VERSION-$f" -t "$IMAGE:$f" .
  fi
done
