# Example Dataset

This directory contains a small synthetic NIfTI dataset for checking the data-loading pipeline. It is not a medical dataset and must not be used for scientific evaluation.

The directory names follow `data_transforms.py`:

```text
dataset/
  imagesTr_ct/    imagesTr_t1/    imagesTr_t1c/    imagesTr_t2/
  imagesVal_ct/   imagesVal_t1/   imagesVal_t1c/   imagesVal_t2/
  imagesTs_ct/    imagesTs_t1/    imagesTs_t1c/    imagesTs_t2/
  labelsTr/       labelsTr1/      labelsTr2/        labelsTr3/  labelsTr4/
  labelsVal/      labelsVal1/     labelsVal2/       labelsVal3/ labelsVal4/
  labelsTs/       labelsTs1/      labelsTs2/        labelsTs3/  labelsTs4/
```

Each split contains one or more matching case names across all modality and label directories. The files are `96 x 96 x 96` NIfTI volumes so they can be used with the default crop size.

Regenerate the examples with:

```bash
python create_example_dataset.py
```
