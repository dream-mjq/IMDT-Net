from pathlib import Path

import nibabel as nib
import numpy as np


ROOT = Path(__file__).resolve().parent
SHAPE = (96, 96, 96)
AFFINE = np.eye(4, dtype=np.float32)


def make_image(case_index, modality_index):
    z, y, x = np.indices(SHAPE, dtype=np.float32)
    center = np.array([48, 48, 48], dtype=np.float32)
    center += np.array([case_index * 3, modality_index * 2, -modality_index], dtype=np.float32)
    radius = 10 + modality_index
    sphere = ((z - center[0]) ** 2 + (y - center[1]) ** 2 + (x - center[2]) ** 2) < radius ** 2
    image = np.full(SHAPE, modality_index * 0.1, dtype=np.float32)
    image += sphere.astype(np.float32) * (0.5 + case_index * 0.05)
    image += (z / SHAPE[0]) * 0.05
    return image


def make_label(case_index, label_index):
    z, y, x = np.indices(SHAPE, dtype=np.float32)
    center = np.array([48, 48, 48], dtype=np.float32)
    center += np.array([label_index * 2, -case_index * 2, label_index], dtype=np.float32)
    radius = 8 - min(label_index, 3)
    mask = ((z - center[0]) ** 2 + (y - center[1]) ** 2 + (x - center[2]) ** 2) < radius ** 2
    return mask.astype(np.uint8)


def save_volume(array, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(array, AFFINE), str(path))


def generate_split(split_name, split_code, case_count):
    image_dirs = [
        f"images{split_code}_ct",
        f"images{split_code}_t1",
        f"images{split_code}_t1c",
        f"images{split_code}_t2",
    ]
    label_dirs = [
        f"labels{split_code}",
        f"labels{split_code}1",
        f"labels{split_code}2",
        f"labels{split_code}3",
        f"labels{split_code}4",
    ]
    for case_index in range(1, case_count + 1):
        case_name = f"case_{split_name}_{case_index:04d}.nii.gz"
        for modality_index, directory in enumerate(image_dirs):
            save_volume(make_image(case_index, modality_index), ROOT / directory / case_name)
        for label_index, directory in enumerate(label_dirs):
            save_volume(make_label(case_index, label_index), ROOT / directory / case_name)


if __name__ == "__main__":
    generate_split("train", "Tr", 2)
    generate_split("val", "Val", 1)
    generate_split("test", "Ts", 1)
    print(f"Generated example dataset in {ROOT}")
