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
- `test_missing.py`: run inference with an explicitly selected missing-modality combination.
- `benchmark_models.py`: measure parameter count, FLOPs, inference time, and peak GPU memory.
- `evaluate_segmentation.py`: calculate Dice and ASSD metrics.
- `train.sh`: train the model and validate it during training.
- `test.sh`: run inference on the test set using the best validation checkpoint.
- `test_missing.sh`: run missing-modality inference using the selected modality combination.
- `test_evaluate.sh`: calculate test-set Dice and ASSD metrics.

The repository includes a small synthetic NIfTI dataset under `dataset/` for checking the data-loading pipeline. Run the scripts from the repository directory, or override the paths with `DATASET_ROOT`, `OUTPUT_ROOT`, and `GPU`.

## Datasets

The experiments use the following publicly available datasets:

- [HaN-Seg](https://zenodo.org/records/7442914)
- [SegRap2023](https://segrap2023.grand-challenge.org/)

## Networks

The primary model is `imdt_net`. Additional comparison models are `unet2`, `segdino`, `serp_mamba`, `3DUXNET`, `SwinUNETR`, and `UNETR2` (the local UNETR++ implementation).

The network implementations are kept in `networks/`. SegDINO and Serp-Mamba are defined separately in `segdino.py` and `serp_mamba.py`; their shared encoder, fusion, and decoder blocks are in `comparison_common.py`.

## Training Stages

Stage 1 uses ordinary backpropagation:

```bash
python train.py --dataset npc --network imdt_net --stage stage1 ...
```

For `imdt_net`, stage 1 uses task-specific gradient blocking: MRI features are detached before the OAR branch, and CT features are detached before the tumor branch. Stage 2 removes these `detach()` operations. It first applies MGDA to the four tumor tasks separately for the tumor decoder group and the shared encoder/adapter group, then applies CAGrad between the OAR gradient and the MGDA-balanced tumor gradient in the shared encoder/adapter group.

Stage 2 uses MGDA and CAGrad hierarchical gradient surgery:

```bash
python train.py --dataset npc --network imdt_net --stage stage2 --surgery_c 0.4 ...
```

## Missing-Modality Inference

`test_missing.py` supports the modality combinations used by the four-input model. The CT modality is always present; the other three modalities are selected with `--modality_combination`:

```text
0: CT
1: CT + T1
2: CT + T1C
3: CT + T2
4: CT + T1 + T1C
5: CT + T1 + T2
6: CT + T1C + T2
7: CT + T1 + T2 + T1C
```

Run the default full-modality configuration with the `imdt_net` checkpoint:

```bash
./test_missing.sh
```

Run a missing-modality case, for example CT + T1 + T2:

```bash
MODALITY_COMBINATION=4 GPU=2 ./test_missing.sh
```

By default, `test_missing.sh` loads `${OUTPUT_ROOT}/training_missing/best_metric_model.pth` with the `imdt_net` model:

```bash
NETWORK=imdt_net \\
WEIGHTS=/path/to/best_metric_model.pth \\
MODALITY_COMBINATION=4 GPU=2 ./test_missing.sh
```
