#!/usr/bin/env bash
set -euo pipefail

# Track 1 (Self-Generated Offline Primary): Llama-3-8B-Instruct + llama3-ultrafeedback-armorm
# Method: RG-TPO (Ours: 1-Parameter, Reference-Free, KL-Free, Sigmoid-Free)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_DIR}"

PYTHON_BIN="${PYTHON_BIN:-/mnt/workspace/yangyijie/install/miniconda3/envs/trrl_vllm_swift/bin/python}"
ACCELERATE_BIN="${ACCELERATE_BIN:-$(dirname "${PYTHON_BIN}")/accelerate}"

NUM_GPUS="${NUM_GPUS:-4}"
PER_DEVICE_BS="${PER_DEVICE_BS:-2}"
# Global batch = NUM_GPUS * PER_DEVICE_BS * GRAD_ACCUM = 128
GRAD_ACCUM="${GRAD_ACCUM:-$((128 / (NUM_GPUS * PER_DEVICE_BS)))}"

MODEL_PATH="${MODEL_PATH:-${REPO_DIR}/models/llama3_8b_instruct}"
TRAIN_JSONL="${TRAIN_JSONL:-${REPO_DIR}/data/processed/track1_llama3_instruct_armorm/train.jsonl}"
VAL_JSONL="${VAL_JSONL:-${REPO_DIR}/data/processed/track1_llama3_instruct_armorm/val_500.jsonl}"

TAU="${TAU:-0.50}"
LR="${LR:-8e-7}"
EPOCHS="${EPOCHS:-1.0}"
MAX_STEPS="${MAX_STEPS:--1}"
LR_SCHED="${LR_SCHED:-cosine}"
FLIP_NOISE="${FLIP_NOISE:-0.0}"
SEED="${SEED:-42}"
DS_CONFIG="${DS_CONFIG:-${REPO_DIR}/scripts/ds_zero2_bf16.json}"
RUN_NAME="${RUN_NAME:-track1_rg_tpo_tau${TAU}_lr${LR}_ep${EPOCHS}_seed${SEED}}"
OUTPUT_DIR="${OUTPUT_DIR:-${REPO_DIR}/outputs/${RUN_NAME}}"

export TOKENIZERS_PARALLELISM=false
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"

echo "[Launch] Track 1 RG-TPO | GPUs=${NUM_GPUS} | GlobalBS=$((NUM_GPUS * PER_DEVICE_BS * GRAD_ACCUM)) | tau=${TAU} | lr=${LR} | out=${OUTPUT_DIR}"

"${ACCELERATE_BIN}" launch \
  --num_processes "${NUM_GPUS}" \
  --mixed_precision bf16 \
  --use_deepspeed \
  --deepspeed_config_file "${DS_CONFIG}" \
  "${REPO_DIR}/train_preference.py" \
  --model_name_or_path "${MODEL_PATH}" \
  --train_jsonl "${TRAIN_JSONL}" \
  --val_jsonl "${VAL_JSONL}" \
  --output_dir "${OUTPUT_DIR}" \
  --loss_type rg_tpo \
  --tau "${TAU}" \
  --per_device_train_batch_size "${PER_DEVICE_BS}" \
  --per_device_eval_batch_size "${PER_DEVICE_BS}" \
  --gradient_accumulation_steps "${GRAD_ACCUM}" \
  --learning_rate "${LR}" \
  --num_train_epochs "${EPOCHS}" \
  --max_steps "${MAX_STEPS}" \
  --lr_scheduler_type "${LR_SCHED}" \
  --warmup_ratio 0.10 \
  --max_length 2048 \
  --max_prompt_length 1800 \
  --lm_head_chunk_size 512 \
  --flip_noise_rate "${FLIP_NOISE}" \
  --logging_steps 5 \
  --eval_steps 100 \
  --save_steps 150 \
  --seed "${SEED}"
