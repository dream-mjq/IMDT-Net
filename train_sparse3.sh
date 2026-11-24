#!/usr/bin/env bash
set -euo pipefail

export PYTHONHASHSEED=0

python /data/mjq/3DUXnet/review_if/train_multimodal.py \
  --root /data/mjq/3DUXnet/data/task20_NPC \
  --output /data/mjq/3DUXnet/npc_compare_moe/ct_mutil_moe_dual_sparse3 \
  --dataset feta --network fusion_dual_sparse3 --stage stage1 --mode train --pretrain False \
  --batch_size 2 --crop_sample 2 --lr 0.001 --optim AdamW \
  --max_iter 36000 --eval_step 1800 --gpu 6 --cache_rate 0.2 \
  --num_workers 16 --seed 0

python /data/mjq/3DUXnet/review_if/test_multimodal.py \
  --root /data/mjq/3DUXnet/data/task20_NPC \
  --output /data/mjq/3DUXnet/result_npc_compare_moe/ct_mutil_moe_dual_sparse3 \
  --dataset feta --network fusion_dual_sparse3 \
  --trained_weights /data/mjq/3DUXnet/npc_compare_moe/ct_mutil_moe_dual_sparse3/best_metric_model.pth \
  --mode test --sw_batch_size 4 --overlap 0.7 --gpu 6 --cache_rate 0.2 \
  --num_workers 12 --modality_combination 7

python /data/mjq/3DUXnet/review_if/evaluate_segmentation.py \
  --root /data/mjq/3DUXnet/data/task20_NPC \
  --pred /data/mjq/3DUXnet/result_npc_compare_moe/ct_mutil_moe_dual_sparse3
