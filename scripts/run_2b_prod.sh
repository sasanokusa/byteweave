#!/usr/bin/env bash
# Auto-resuming production pretraining launcher for ByteWeave (2B Pareto or 2B Turbo).
# Example:
#   BYTEWEAVE_DATA=/path/to/corpus PRESET=2b-pareto ./scripts/run_2b_prod.sh
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${BYTEWEAVE_WORK:-$REPO_ROOT}"
DOCKER_WRAPPER="${REPO_ROOT}/scripts/run_docker.sh"

PRESET="${PRESET:-2b-pareto}"
RUN_NAME="${RUN_NAME:-byteweave_${PRESET}}"
RUN_DIR="${WORK}/runs/${RUN_NAME}"
MICRO_BS="${MICRO_BS:-24}"
BATCH_BYTES="${BATCH_BYTES:-4128768}"
TOTAL_BYTES="${TOTAL_BYTES:-90000000000}"
DATA_ROOT="${DATA_ROOT:-/data/corpus}"
TOKENIZER_JSON="${TOKENIZER_JSON:-/data/tokenizer.json}"
JBLIMP_PATH="${JBLIMP_PATH:-}"

mkdir -p "${RUN_DIR}"

DMON_PID=""
cleanup() {
  if [ -n "${DMON_PID}" ] && kill -0 "${DMON_PID}" 2>/dev/null; then
    kill "${DMON_PID}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

if command -v nvidia-smi >/dev/null 2>&1; then
  nvidia-smi --query-gpu=timestamp,utilization.gpu,clocks.gr,power.draw,temperature.gpu --format=csv -l 60 \
    >> "${RUN_DIR}/gpu.csv" 2>&1 &
  DMON_PID=$!
fi

MAX_TRIES="${MAX_TRIES:-20}"
TRY=0

while [ "${TRY}" -lt "${MAX_TRIES}" ]; do
  TRY=$((TRY + 1))
  if [ -f "${RUN_DIR}/COMPLETE" ]; then
    echo "[prod] Training already marked COMPLETE."
    exit 0
  fi

  echo "[prod] Launch try ${TRY}/${MAX_TRIES} at $(date '+%Y-%m-%d %H:%M:%S %Z') -> ${RUN_DIR}"
  set +e
  "${DOCKER_WRAPPER}" python3 -u -m byteweave.train \
    --preset "${PRESET}" \
    --data_root "${DATA_ROOT}" \
    --tokenizer_json "${TOKENIZER_JSON}" \
    --jblimp_path "${JBLIMP_PATH}" \
    --seq_bytes 8192 \
    --micro_bs "${MICRO_BS}" \
    --batch_bytes "${BATCH_BYTES}" \
    --total_bytes "${TOTAL_BYTES}" \
    --lr 1.0e-3 \
    --adam_lr_scale 0.8 \
    --min_lr_ratio 0.02 \
    --wd 0.1 \
    --grad_clip 1.0 \
    --warmup_steps 150 \
    --decay_frac 0.15 \
    --z_loss 1e-4 \
    --aux_bias_gamma 5e-3 \
    --compile \
    --log_every 5 \
    --eval_every 200 \
    --eval_windows 8 \
    --jblimp_every 1000 \
    --save_every 150 \
    --milestone_every 4000 \
    --resume auto \
    --out "/work/runs/${RUN_NAME}"
  RC=$?
  set -e

  if [ "${RC}" -eq 0 ]; then
    touch "${RUN_DIR}/COMPLETE"
    echo "[prod] COMPLETE cleanly at $(date '+%Y-%m-%d %H:%M:%S %Z')!"
    exit 0
  fi
  echo "[prod][warn] Exited with rc=${RC} on try ${TRY}; sleeping 20s before auto-resume..."
  sleep 20
done

echo "[prod][ERROR] Reached MAX_TRIES=${MAX_TRIES} without clean completion."
exit 1
