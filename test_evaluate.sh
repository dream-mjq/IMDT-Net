#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATASET_ROOT="${DATASET_ROOT:-${PROJECT_ROOT}/dataset}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/outputs}"

python "${PROJECT_ROOT}/evaluate_segmentation.py" \
  --root "${DATASET_ROOT}" \
  --pred "${OUTPUT_ROOT}/predictions" \
  --save "${OUTPUT_ROOT}/metrics"
