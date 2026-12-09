#!/usr/bin/env bash
# Generic Docker launcher for ByteWeave on CUDA / Blackwell hosts (e.g. GB10, RTX PRO 6000).
# Configure via environment variables:
#   BYTEWEAVE_WORK   - Workspace root mounted to /work (default: current repo parent)
#   BYTEWEAVE_DATA   - Read-only corpus/eval root mounted to /data:ro (optional)
#   BYTEWEAVE_PYDEPS - Optional extra Python site-packages mounted to /pydeps:ro
#   BYTEWEAVE_IMAGE  - Container image (default: lmsysorg/sglang:v0.5.19-cu130)
#   BYTEWEAVE_MEM    - Docker hard memory cap (e.g. 96g on unified-memory GB10; empty for unlimited)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK_DIR="${BYTEWEAVE_WORK:-$REPO_ROOT}"
DATA_DIR="${BYTEWEAVE_DATA:-}"
PYDEPS_DIR="${BYTEWEAVE_PYDEPS:-}"
IMAGE="${BYTEWEAVE_IMAGE:-lmsysorg/sglang:v0.5.19-cu130}"
MEM_CAP="${BYTEWEAVE_MEM:-}"

mkdir -p "${WORK_DIR}/.cache/inductor" "${WORK_DIR}/.cache/triton" "${WORK_DIR}/.cache/so" "${WORK_DIR}/runs"

DOCKER_ARGS=(
  --rm
  --gpus all
  --ipc=host
  --ulimit memlock=-1
  --ulimit stack=67108864
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  -e TORCHINDUCTOR_CACHE_DIR=/work/.cache/inductor
  -e TRITON_CACHE_DIR=/work/.cache/triton
  -e BYTEWEAVE_SO_DIR=/work/.cache/so
  -e OMP_NUM_THREADS=16
  -v "${WORK_DIR}:/work"
  -w /work
)

PYPATH="/work"
if [ -n "${PYDEPS_DIR}" ] && [ -d "${PYDEPS_DIR}" ]; then
  DOCKER_ARGS+=(-v "${PYDEPS_DIR}:/pydeps:ro")
  PYPATH="/pydeps:${PYPATH}"
fi
if [ -n "${DATA_DIR}" ] && [ -d "${DATA_DIR}" ]; then
  DOCKER_ARGS+=(-v "${DATA_DIR}:/data:ro")
fi
if [ -n "${MEM_CAP}" ]; then
  DOCKER_ARGS+=(--memory="${MEM_CAP}" --memory-swap="${MEM_CAP}")
fi

DOCKER_ARGS+=(-e "PYTHONPATH=${PYPATH}")

exec docker run "${DOCKER_ARGS[@]}" "${IMAGE}" "$@"
