# Multimodal NPC Segmentation

This directory contains the training, inference, benchmarking, and evaluation code for the multimodal NPC segmentation experiments.

## Environment

```bash
conda create -n tumor python=3.8
conda activate tumor
pip install -r requirements.txt
```

## Main Entry Points

- `train_multimodal.py`: train with `stage1` ordinary backpropagation or `stage2` hierarchical gradient surgery.
- `test_multimodal.py`: run multimodal segmentation inference.
- `benchmark_models.py`: measure parameter count, FLOPs, inference time, and peak GPU memory.
- `evaluate_segmentation.py`: calculate Dice and ASSD metrics.
- `train_sparse3.sh`: example end-to-end train, test, and evaluation command.

## Networks

The primary model is `fusion_dual_sparse3`. Additional comparison models are `unet2`, `segdino`, `serp_mamba`, `3DUXNET`, `SwinUNETR`, and `UNETR2` (the local UNETR++ implementation).

The network implementations are kept in `networks/`. SegDINO and Serp-Mamba are defined separately in `segdino.py` and `serp_mamba.py`; their shared encoder, fusion, and decoder blocks are in `comparison_common.py`.

## Training Stages

Stage 1 uses ordinary backpropagation:

```bash
python train_multimodal.py --network fusion_dual_sparse3 --stage stage1 ...
```

Stage 2 uses MGDA and CAGrad hierarchical gradient surgery:

```bash
python train_multimodal.py --network fusion_dual_sparse3 --stage stage2 --surgery_c 0.4 ...
```
