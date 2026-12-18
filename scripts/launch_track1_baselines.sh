#!/usr/bin/env bash
set -euo pipefail

# Track 1 Unified Baseline Launcher: METHOD=dpo | simpo | alphapo
# Base Model: Meta-Llama-3-8B-Instruct | Dataset: llama3-ultrafeedback-armorm
# Uses identical model, preprocessed dataset, global batch (128), and trainer loop as RG-TPO.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_DIR}"

METHOD="${METHOD:-simpo}"  # dpo | simpo | alphapo
PYTHON_BIN="${PYTHON_BIN:-/mnt/workspace/yangyijie/install/miniconda3/envs/trrl_vllm_swift/bin/python}"
ACCELERATE_BIN="${ACCELERATE_BIN:-$(dirname "${PYTHON_BIN}")/accelerate}"

NUM_GPUS="${NUM_GPUS:-8}"

# Official Llama-3-8B-Instruct (ArmoRM) Table 3 defaults (SimPO v0.2 & AlphaPO ICML'25)
case "${METHOD}" in
  dpo)
    BETA="${BETA:-0.01}"
    GAMMA_RATIO="${GAMMA_RATIO:-0.0}"
    ALPHA="${ALPHA:-0.0}"
    LR="${LR:-3e-7}"
    PER_DEVICE_BS="${PER_DEVICE_BS:-2}"
    ;;
  simpo)
    BETA="${BETA:-10.0}"
    GAMMA_RATIO="${GAMMA_RATIO:-0.3}"
    ALPHA="${ALPHA:-0.0}"
    LR="${LR:-1e-6}"
    PER_DEVICE_BS="${PER_DEVICE_BS:-4}"
    ;;
  alphapo)
    BETA="${BETA:-10.0}"
    GAMMA_RATIO="${GAMMA_RATIO:-0.3}"
    ALPHA="${ALPHA:-0.25}"
    LR="${LR:-1.1e-6}"
    PER_DEVICE_BS="${PER_DEVICE_BS:-4}"
    ;;
  *)
    echo "Unknown METHOD=${METHOD}. Must be one of: dpo, simpo, alphapo" >&2
    exit 1
    ;;
esac

GRAD_ACCUM="${GRAD_ACCUM:-$((128 / (NUM_GPUS * PER_DEVICE_BS)))}"

MODEL_PATH="${MODEL_PATH:-${REPO_DIR}/models/llama3_8b_instruct}"
TRAIN_JSONL="${TRAIN_JSONL:-${REPO_DIR}/data/processed/track1_llama3_instruct_armorm/train.jsonl}"
VAL_JSONL="${VAL_JSONL:-${REPO_DIR}/data/processed/track1_llama3_instruct_armorm/val_500.jsonl}"

RUN_FOREVER="${RUN_FOREVER:-1}"
EPOCHS="${EPOCHS:-1.0}"
MAX_STEPS="${MAX_STEPS:--1}"
if [[ "${RUN_FOREVER}" == "1" ]]; then
  LR_SCHED="${LR_SCHED:-constant}"
  WARMUP_STEPS="${WARMUP_STEPS:-47}"
  EP_TAG="inf"
else
  LR_SCHED="${LR_SCHED:-cosine}"
  WARMUP_STEPS="${WARMUP_STEPS:--1}"
  EP_TAG="ep${EPOCHS}"
fi

LOGGING_STEPS="${LOGGING_STEPS:-5}"
EVAL_STEPS="${EVAL_STEPS:-100}"
SAVE_STEPS="${SAVE_STEPS:-200}"
FLIP_NOISE="${FLIP_NOISE:-0.0}"
SEED="${SEED:-42}"
MAIN_PORT="${MAIN_PORT:-29500}"
DS_CONFIG="${DS_CONFIG:-${REPO_DIR}/scripts/ds_zero2_bf16.json}"
RUN_NAME="${RUN_NAME:-track1_${METHOD}_b${BETA}_lr${LR}_${EP_TAG}_seed${SEED}}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_DIR}/outputs/${RUN_NAME}}"

# Prevent PAI-DLC single-node PyTorchJob injected env vars from clashing with torchrun/accelerate.
unset RANK LOCAL_RANK WORLD_SIZE MASTER_ADDR MASTER_PORT

export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"
export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export TORCH_NCCL_ASYNC_ERROR_HANDLING=1

EXTRA_ARGS=()
if [[ "${RUN_FOREVER}" == "1" ]]; then
  EXTRA_ARGS+=(--run_forever)
fi

echo "[Launch] Track 1 Baseline (${METHOD}) | GPUs=${NUM_GPUS} | PerDevBS=${PER_DEVICE_BS} | GA=${GRAD_ACCUM} | GlobalBS=$((NUM_GPUS * PER_DEVICE_BS * GRAD_ACCUM)) | beta=${BETA} | gamma_ratio=${GAMMA_RATIO} | alpha=${ALPHA} | lr=${LR} | sched=${LR_SCHED} | warmup_steps=${WARMUP_STEPS} | run_forever=${RUN_FOREVER} | save_steps=${SAVE_STEPS} | out=${OUTPUT_DIR}"

"${PYTHON_BIN}" -m accelerate.commands.launch \
  --num_processes "${NUM_GPUS}" \
  --num_machines 1 \
  --main_process_port "${MAIN_PORT}" \
  --mixed_precision bf16 \
  --use_deepspeed \
  --deepspeed_config_file "${DS_CONFIG}" \
  "${REPO_DIR}/train_preference.py" \
  --model_name_or_path "${MODEL_PATH}" \
  --train_jsonl "${TRAIN_JSONL}" \
  --val_jsonl "${VAL_JSONL}" \
  --output_dir "${OUTPUT_DIR}" \
  --loss_type "${METHOD}" \
  --beta "${BETA}" \
  --gamma_beta_ratio "${GAMMA_RATIO}" \
  --alpha "${ALPHA}" \
  --per_device_train_batch_size "${PER_DEVICE_BS}" \
  --per_device_eval_batch_size "${PER_DEVICE_BS}" \
  --gradient_accumulation_steps "${GRAD_ACCUM}" \
  --learning_rate "${LR}" \
  --num_train_epochs "${EPOCHS}" \
  --max_steps "${MAX_STEPS}" \
  --lr_scheduler_type "${LR_SCHED}" \
  --warmup_ratio 0.10 \
  --warmup_steps "${WARMUP_STEPS}" \
  --max_length 2048 \
  --max_prompt_length 1800 \
  --lm_head_chunk_size 512 \
  --flip_noise_rate "${FLIP_NOISE}" \
  --logging_steps "${LOGGING_STEPS}" \
  --eval_steps "${EVAL_STEPS}" \
  --save_steps "${SAVE_STEPS}" \
  --seed "${SEED}" \
  "${EXTRA_ARGS[@]}"
