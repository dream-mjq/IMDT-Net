import argparse
import os

import torch
from monai.data import CacheDataset, DataLoader, decollate_batch
from monai.inferers import sliding_window_inference
from monai.utils import set_determinism

from data_transforms import data_loader, data_transforms, infer_post_transforms
from networks.imdt_net import UNet3D_Robust_dual_sparse3
from networks.fusion_missing import UNet3D_Robust
from networks.uxnet import UXNET_mutil_encode
from networks.unetrpp import UNETRPP4E2D
from networks.unet_dual_decoder import UNetDualDecoder
from networks.segdino import SegDINO3DComparison
from networks.serp_mamba import SerpMamba3DComparison
from networks.multitask_adapter import MultiTaskOutputAdapter
from networks.swin_unetr import SwinUNETR


MODALITY_COMBINATIONS = {
    0: [True, False, False, False],
    1: [True, True, False, False],
    2: [True, False, True, False],
    3: [True, False, False, True],
    4: [True, True, True, False],
    5: [True, True, False, True],
    6: [True, False, True, True],
    7: [True, True, True, True],
}


def build_model(network, out_classes, device):
    if network == "fusion":
        model = UNet3D_Robust(in_modalities=4)
    elif network == "imdt_net":
        model = UNet3D_Robust_dual_sparse3(in_modalities=4)
    elif network == "unet2":
        model = UNetDualDecoder(img_ch=4, output_ch=1)
    elif network == "segdino":
        model = SegDINO3DComparison(in_modalities=4)
    elif network == "serp_mamba":
        model = SerpMamba3DComparison(in_modalities=4)
    elif network == "3DUXNET":
        model = UXNET_mutil_encode(
            in_chans=1,
            out_chans=out_classes,
            depths=[2, 2, 2, 2],
            feat_size=[32, 64, 128, 256],
            drop_path_rate=0,
            layer_scale_init_value=1e-6,
            spatial_dims=3,
        )
    elif network == "SwinUNETR":
        model = MultiTaskOutputAdapter(
            SwinUNETR(
                img_size=(96, 96, 96),
                in_channels=4,
                out_channels=out_classes,
                feature_size=48,
            ),
            feature_channels=out_classes,
            organ_channels=out_classes,
        )
    elif network == "UNETR2":
        model = UNETRPP4E2D(
            in_channels=4,
            out_channels=out_classes,
            img_size=(96, 96, 96),
            feature_size=16,
            num_heads=4,
        )
    else:
        raise ValueError(f"Unsupported network: {network}")
    return model.to(device)


def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    set_determinism(seed=args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("test_missing.py requires a CUDA device")

    if args.modality_combination not in MODALITY_COMBINATIONS:
        raise ValueError("modality_combination must be an integer from 0 to 7")
    selected_combination = MODALITY_COMBINATIONS[args.modality_combination]
    print(f"Using modality combination {args.modality_combination}: {selected_combination}")

    test_samples, out_classes = data_loader(args)
    test_files = [
        {
            "image": image_name1,
            "image2": image_name2,
            "image3": image_name3,
            "image4": image_name4,
        }
        for image_name1, image_name2, image_name3, image_name4 in zip(
            test_samples["image"],
            test_samples["image2"],
            test_samples["image3"],
            test_samples["image4"],
        )
    ]
    if not test_files:
        raise FileNotFoundError(f"No test cases found under {args.root}")

    test_transforms = data_transforms(args)
    test_ds = CacheDataset(
        data=test_files,
        transform=test_transforms,
        cache_rate=args.cache_rate,
        num_workers=args.num_workers,
    )
    test_loader = DataLoader(test_ds, batch_size=1, num_workers=args.num_workers)

    model = build_model(args.network, out_classes, device)
    checkpoint = torch.load(args.trained_weights, map_location=device)
    model.load_state_dict(checkpoint)
    model.eval()

    post_transforms = {
        name: infer_post_transforms(args, test_transforms, out_classes, modality=name)
        for name in ("organ", "GTV_n", "GTV_p", "ctv_63", "ctv_70")
    }

    with torch.no_grad():
        for test_data in test_loader:
            modalities = [
                test_data["image"].to(device),
                test_data["image2"].to(device),
                test_data["image3"].to(device),
                test_data["image4"].to(device),
            ]
            for index, use_modality in enumerate(selected_combination):
                if not use_modality:
                    modalities[index] = torch.zeros_like(modalities[index])
            images = torch.cat(modalities, dim=1)

            if args.network in {"fusion", "imdt_net"}:
                predictor = lambda patch: model(
                    patch, modality_code=args.modality_combination
                )
            else:
                predictor = model
            predictions = sliding_window_inference(
                images,
                roi_size=(96, 96, 96),
                sw_batch_size=args.sw_batch_size,
                predictor=predictor,
                overlap=args.overlap,
            )

            prediction_names = ("organ", "GTV_n", "GTV_p", "ctv_63", "ctv_70")
            for output_index, name in enumerate(prediction_names):
                output_data = test_data.copy()
                output_data["pred"] = predictions[output_index]
                for item in decollate_batch(output_data):
                    post_transforms[name](item)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Inference with explicitly missing multimodal inputs"
    )
    parser.add_argument("--root", required=True, help="Dataset root directory")
    parser.add_argument("--output", required=True, help="Prediction output directory")
    parser.add_argument("--dataset", default="npc", choices=["npc"])
    parser.add_argument(
        "--network",
        default="imdt_net",
        choices=[
            "fusion",
            "imdt_net",
            "unet2",
            "segdino",
            "serp_mamba",
            "3DUXNET",
            "SwinUNETR",
            "UNETR2",
        ],
    )
    parser.add_argument("--trained_weights", required=True)
    parser.add_argument("--mode", default="test", choices=["test"])
    parser.add_argument("--sw_batch_size", type=int, default=4)
    parser.add_argument("--overlap", type=float, default=0.7)
    parser.add_argument("--modality_combination", type=int, default=7)
    parser.add_argument("--gpu", default="0")
    parser.add_argument("--cache_rate", type=float, default=0.2)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=0)
    main(parser.parse_args())
