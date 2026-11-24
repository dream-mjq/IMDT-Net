import os
import argparse
import torch
from monai.utils import set_determinism
from monai.inferers import sliding_window_inference
from monai.data import CacheDataset

try:
    from fvcore.nn import FlopCountAnalysis
except ImportError:
    print("\n[Warning] fvcore not found. Please run: pip install fvcore")

from benchmark_data import data_loader, data_transforms

from networks.uxnet import UXNET_mutil_encode
from networks.unet_dual_decoder import UNetDualDecoder
from networks.segdino import SegDINO3DComparison
from networks.serp_mamba import SerpMamba3DComparison
from networks.fusion_sparse3 import UNet3D_Robust_dual_sparse3
from networks.unetrpp import UNETRPP4E2D
from networks.swin_unetr import SwinUNETR

def count_parameters(model):
    """Print total and trainable parameter counts."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("\n" + "="*40)
    print("--- Model Parameters ---")
    print(f"Total Parameters: {total_params / 1_000_000:.2f} M")
    print(f"Trainable Parameters: {trainable_params / 1_000_000:.2f} M")

def compute_flops(model, roi_size=(96, 96, 96), in_channels=4):
    """Compute FLOPs for one input patch."""
    device = next(model.parameters()).device
    dummy_input = torch.randn(1, in_channels, *roi_size).to(device)
    
    model.eval()
    try:
        flops = FlopCountAnalysis(model, dummy_input)
        total_flops = flops.total()
        print("--- Computational Complexity ---")
        print(f"Input size (HxWxD): {roi_size}")
        print(f"FLOPs per patch: {total_flops / 1_000_000_000:.2f} GFLOPs")
    except Exception as e:
        print(f"Could not compute FLOPs: {e}")
    print("="*40 + "\n")

def main(args):
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    set_determinism(seed=0)
    
                                
    test_samples, out_classes = data_loader(args)
    test_files = [
        {"image": i1, "image2": i2, "image3": i3, "image4": i4}
        for i1, i2, i3, i4 in zip(
            test_samples['image'], test_samples['image2'],
            test_samples['image3'], test_samples['image4']
        )
    ]

    test_transforms = data_transforms(args)
    test_ds = CacheDataset(
        data=test_files, transform=test_transforms,
        cache_rate=args.cache_rate, num_workers=args.num_workers
    )

                                           
    target_idx = args.sample_idx
    if args.sample_name is not None:
        found = False
        for i, file_info in enumerate(test_files):
            if args.sample_name in file_info['image']:
                target_idx = i
                found = True
                break
        if not found:
            print(f"Warning: No matching sample for '{args.sample_name}', using index {target_idx}")

    if target_idx >= len(test_ds):
        target_idx = 0

    print(f"\nTarget Sample: {test_files[target_idx]['image']}")
    
    raw_data = test_ds[target_idx]
    test_data = {k: v.unsqueeze(0) if isinstance(v, torch.Tensor) else v for k, v in raw_data.items()}

                                 
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if args.network == 'unet2':
        model = UNetDualDecoder(img_ch=4, output_ch=1)
    elif args.network == 'fusion_dual_sparse3':
        model = UNet3D_Robust_dual_sparse3(in_modalities=4)
    elif args.network == 'segdino':
        model = SegDINO3DComparison(in_modalities=4).cuda()
    elif args.network == 'serp_mamba':
        model = SerpMamba3DComparison(in_modalities=4).cuda()
    
    elif args.network == '3DUXNET':
        model = UXNET_mutil_encode(
            in_chans=1, out_chans=out_classes, depths=[2, 2, 2, 2],
            feat_size=[32, 64, 128, 256], drop_path_rate=0,
            layer_scale_init_value=1e-6, spatial_dims=3,
        )
    elif args.network == 'SwinUNETR':
        model = SwinUNETR(img_size=(96, 96, 96), in_channels=4, out_channels=out_classes, feature_size=48)
    elif args.network == 'UNETR2':
        model = UNETRPP4E2D(
            in_channels=4,
            out_channels=out_classes,
            img_size=(96, 96, 96),
            feature_size=16,
            num_heads=4,
        )
    else:
        raise ValueError(f"Network '{args.network}' unrecognized.")

    model.to(device)
    count_parameters(model)
    compute_flops(model, roi_size=(96, 96, 96), in_channels=4)
    model.eval()

                                              
    mod_combs = {
        0: [True, False, False, False], 1: [True, True, False, False],
        2: [True, False, True, False], 3: [True, False, False, True],
        4: [True, True, True, False], 5: [True, True, False, True],
        6: [True, False, True, True], 7: [True, True, True, True]
    }
    selected_mod = mod_combs.get(args.modality_combination, [True]*4)

                          
    with torch.no_grad():
        modalities = [test_data["image"], test_data["image2"], test_data["image3"], test_data["image4"]]
        for idx, use in enumerate(selected_mod):
            if not use: modalities[idx] = torch.zeros_like(modalities[idx])
        
        input_tensor = torch.cat(modalities, dim=1).to(device)
        roi_size = (96, 96, 96)

        if torch.cuda.is_available():
            print("Performing benchmark...")
            print(f"Input tensor shape: {input_tensor.shape}")
            _ = sliding_window_inference(input_tensor, roi_size, args.sw_batch_size, model, overlap=args.overlap)
            
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            
            start_event.record()
            _ = sliding_window_inference(input_tensor, roi_size, args.sw_batch_size, model, overlap=args.overlap)
            end_event.record()
            torch.cuda.synchronize()
            
            inf_time = start_event.elapsed_time(end_event) / 1000.0
            peak_mem = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
            
            print("--- Benchmark Result ---")
            print(f"Inference Time: {inf_time:.4f} seconds")
            print(f"Peak Memory: {peak_mem:.2f} MB")
            print("="*40)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='3D UX-Net Benchmark')
    
    parser.add_argument('--root', type=str, default='')
    parser.add_argument('--output', type=str, default='')
    parser.add_argument('--dataset', type=str, default='feta')
    parser.add_argument(
        '--network',
        type=str,
        default='3DUXNET',
        choices=['unet2', 'fusion_dual_sparse3', 'segdino', 'serp_mamba', '3DUXNET', 'SwinUNETR', 'UNETR2'],
    )
    parser.add_argument('--trained_weights', default='')
    parser.add_argument('--mode', type=str, default='test')
    parser.add_argument('--sw_batch_size', type=int, default=4)
    parser.add_argument('--overlap', type=float, default=0.7)
    parser.add_argument('--modality_combination', type=int, default=7)
    parser.add_argument('--gpu', type=str, default='0')
    parser.add_argument('--cache_rate', type=float, default=0.0)
    parser.add_argument('--num_workers', type=int, default=2)
    
    parser.add_argument('--sample_idx', type=int, default=0)
    parser.add_argument('--sample_name', type=str, default=None)

    args = parser.parse_args()
    main(args)
