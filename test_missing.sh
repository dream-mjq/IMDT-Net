#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET_ROOT="${DATASET_ROOT:-${PROJECT_ROOT}/dataset}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs}"
GPU="${GPU:-0}"
MODALITY_COMBINATION="${MODALITY_COMBINATION:-7}"
NETWORK="${NETWORK:-imdt_net}"
WEIGHTS="${WEIGHTS:-${OUTPUT_ROOT}/training_missing/best_metric_model.pth}"

python "${PROJECT_ROOT}/test_missing.py" \
  --root "${DATASET_ROOT}" \
  --output "${OUTPUT_ROOT}/predictions_missing_${MODALITY_COMBINATION}" \
  --dataset npc \
  --network "${NETWORK}" \
  --trained_weights "${WEIGHTS}" \
  --mode test \
  --sw_batch_size 4 \
  --overlap 0.7 \
  --gpu "${GPU}" \
  --cache_rate 0.2 \
  --num_workers 12 \
  --modality_combination "${MODALITY_COMBINATION}"
