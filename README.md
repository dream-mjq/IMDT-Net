# Multimodal NPC Segmentation

This directory contains the training, inference, benchmarking, and evaluation code for the multimodal NPC segmentation experiments.

## Environment

```bash
conda create -n IMDT python=3.8
conda activate IMDT
pip install -r requirements.txt
```

## Main Entry Points

- `train.py`: train with `stage1` ordinary backpropagation or `stage2` hierarchical gradient surgery.
- `test.py`: run multimodal segmentation inference.
- `benchmark_models.py`: measure parameter count, FLOPs, inference time, and peak GPU memory.
- `evaluate_segmentation.py`: calculate Dice and ASSD metrics.
- `train.sh`: train the model and validate it during training.
- `test.sh`: run inference on the test set using the best validation checkpoint.
- `test_evaluate.sh`: calculate test-set Dice and ASSD metrics.

The repository includes a small synthetic NIfTI dataset under `dataset/` for checking the data-loading pipeline. Run the scripts from the repository directory, or override the paths with `DATASET_ROOT`, `OUTPUT_ROOT`, and `GPU`.

## Datasets

The experiments use the following publicly available datasets:

- [HaN-Seg](https://zenodo.org/records/7442914)
- [SegRap2023](https://segrap2023.grand-challenge.org/)

## Networks

The primary model is `fusion_dual_sparse3`. Additional comparison models are `unet2`, `segdino`, `serp_mamba`, `3DUXNET`, `SwinUNETR`, and `UNETR2` (the local UNETR++ implementation).

The network implementations are kept in `networks/`. SegDINO and Serp-Mamba are defined separately in `segdino.py` and `serp_mamba.py`; their shared encoder, fusion, and decoder blocks are in `comparison_common.py`.

## Training Stages

Stage 1 uses ordinary backpropagation:

```bash
python train.py --network fusion_dual_sparse3 --stage stage1 ...
```

Stage 2 uses MGDA and CAGrad hierarchical gradient surgery:

```bash
python train.py --network fusion_dual_sparse3 --stage stage2 --surgery_c 0.4 ...
```
