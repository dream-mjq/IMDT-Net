#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET_ROOT="${DATASET_ROOT:-${PROJECT_ROOT}/dataset}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs}"
GPU="${GPU:-0}"

python "${PROJECT_ROOT}/test.py" \
  --root "${DATASET_ROOT}" \
  --output "${OUTPUT_ROOT}/predictions" \
  --dataset feta \
  --network fusion_dual_sparse3 \
  --trained_weights "${OUTPUT_ROOT}/training/best_metric_model.pth" \
  --mode test \
  --sw_batch_size 4 \
  --overlap 0.7 \
  --gpu "${GPU}" \
  --cache_rate 0.2 \
  --num_workers 12 \
  --modality_combination 7
