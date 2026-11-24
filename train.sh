#!/usr/bin/env bash
set -euo pipefail

export PYTHONHASHSEED=0

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET_ROOT="${DATASET_ROOT:-${PROJECT_ROOT}/dataset}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs}"
GPU="${GPU:-0}"

python "${PROJECT_ROOT}/train.py" \
  --root "${DATASET_ROOT}" \
  --output "${OUTPUT_ROOT}/training" \
  --dataset feta --network fusion_dual_sparse3 --stage stage1 --mode train --pretrain False \
  --batch_size 2 --crop_sample 2 --lr 0.001 --optim AdamW \
  --max_iter 36000 --eval_step 1800 --gpu "${GPU}" --cache_rate 0.2 \
  --num_workers 16 --seed 0
