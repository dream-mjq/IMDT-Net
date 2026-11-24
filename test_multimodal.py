from monai.utils import set_determinism
from monai.inferers import sliding_window_inference
from monai.data import CacheDataset, DataLoader, decollate_batch
import torch
from data_transforms import data_loader, data_transforms, infer_post_transforms
import os
import argparse
from networks.fusion_sparse3 import UNet3D_Robust_dual_sparse3
from networks.uxnet import UXNET_mutil_encode
from networks.unetrpp import UNETRPP4E2D
from networks.unet_dual_decoder import UNetDualDecoder
from networks.segdino import SegDINO3DComparison
from networks.serp_mamba import SerpMamba3DComparison
from networks.multitask_adapter import MultiTaskOutputAdapter
from networks.swin_unetr import SwinUNETR

parser = argparse.ArgumentParser(description='3D UX-Net inference hyperparameters for medical image segmentation')
                
parser.add_argument('--root', type=str, default='', help='Root folder of all your images and labels')
parser.add_argument('--output', type=str, default='', help='Output folder for both tensorboard and the best model')
parser.add_argument('--dataset', type=str, default='feta', help='Datasets: {feta, flare, amos}, Fyi: You can add your dataset here')

                               
parser.add_argument(
    '--network',
    type=str,
    default='3DUXNET',
    choices=['unet2', 'fusion_dual_sparse3', 'segdino', 'serp_mamba', '3DUXNET', 'SwinUNETR', 'UNETR2'],
    help='Network model',
)
parser.add_argument('--trained_weights', default='', help='Path of pretrained/fine-tuned weights')
parser.add_argument('--mode', type=str, default='test', help='Training or testing mode')
parser.add_argument('--sw_batch_size', type=int, default=4, help='Sliding window batch size for inference')
parser.add_argument('--overlap', type=float, default=0.7, help='Sub-volume overlapped percentage')
parser.add_argument('--modality_combination', type=int, default=7, help='Modality combination: 1-7, representing different combinations of 4 modalities')

                   
parser.add_argument('--gpu', type=str, default='0', help='your GPU number')
parser.add_argument('--cache_rate', type=float, default=0.2, help='Cache rate to cache your dataset into GPUs')
parser.add_argument('--num_workers', type=int, default=2, help='Number of workers')

args = parser.parse_args()
os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu

test_samples, out_classes = data_loader(args)
test_files = [
    {"image": image_name1, "image2": image_name2, "image3": image_name3, "image4": image_name4}
    for image_name1, image_name2, image_name3, image_name4 in zip(test_samples['image'], test_samples['image2'], test_samples['image3'], test_samples['image4'])
]

set_determinism(seed=0)
print(len(test_samples))
test_transforms = data_transforms(args)

                       
test_ds = CacheDataset(
    data=test_files, transform=test_transforms, cache_rate=args.cache_rate, num_workers=args.num_workers)
test_loader = DataLoader(test_ds, batch_size=1, num_workers=args.num_workers)
torch.cuda.empty_cache()

                                                       
modality_combinations = {
    0: [True, False, False, False],
    1: [True, True, False, False],
    2: [True, False, True, False],
    3: [True, False, False, True],
    4: [True, True, True, False],
    5: [True, True, False, True],
    6: [True, False, True, True],
    7: [True, True, True, True]
}

                            
device = torch.device("cuda:0")
if args.network == 'unet2':
    model = UNetDualDecoder(img_ch=4, output_ch=1).to(device)
elif args.network == 'fusion_dual_sparse3':
    model = UNet3D_Robust_dual_sparse3(in_modalities=4).to(device)
elif args.network == 'segdino':
    model = SegDINO3DComparison(in_modalities=4).to(device)
elif args.network == 'serp_mamba':
    model = SerpMamba3DComparison(in_modalities=4).to(device)
elif args.network == '3DUXNET':
    model = UXNET_mutil_encode(
        in_chans=1, out_chans=out_classes, depths=[2, 2, 2, 2],
        feat_size=[32, 64, 128, 256], drop_path_rate=0,
        layer_scale_init_value=1e-6, spatial_dims=3,
    ).to(device)
elif args.network == 'SwinUNETR':
    model = MultiTaskOutputAdapter(
        SwinUNETR(img_size=(96, 96, 96), in_channels=4, out_channels=out_classes, feature_size=48),
        feature_channels=out_classes, organ_channels=out_classes,
    ).to(device)
elif args.network == 'UNETR2':
    model = UNETRPP4E2D(
        in_channels=4, out_channels=out_classes, img_size=(96, 96, 96),
        feature_size=16, num_heads=4,
    ).to(device)
model.load_state_dict(torch.load(args.trained_weights))
model.eval()

                                          
selected_combination = modality_combinations.get(args.modality_combination, [True, True, True, True])
print(f"Using modality combination {args.modality_combination}: {selected_combination}")

with torch.no_grad():
    for i, test_data in enumerate(test_loader):
        x1 = test_data["image"].cuda()
        x2 = test_data["image2"].cuda()
        x3 = test_data["image3"].cuda()
        x4 = test_data["image4"].cuda()
        
        modalities = [x1, x2, x3, x4]
        for idx, use_modality in enumerate(selected_combination):
            if not use_modality:
                modalities[idx] = torch.zeros_like(modalities[idx])
        
        images = torch.cat(modalities, dim=1)
        roi_size = (96, 96, 96)
        test_data['pred'] = sliding_window_inference(
            images, roi_size, args.sw_batch_size, model, overlap=args.overlap
        )

        test_data_organ = test_data.copy()
        test_data_GTV_n = test_data.copy()
        test_data_GTV_p = test_data.copy()
        test_data_ctv_63 = test_data.copy()
        test_data_ctv_70 = test_data.copy()
        
        test_data_organ['pred'] = test_data['pred'][0]
        test_data_GTV_n['pred'] = test_data['pred'][1]
        test_data_GTV_p['pred'] = test_data['pred'][2]
        test_data_ctv_63['pred'] = test_data['pred'][3]
        test_data_ctv_70['pred'] = test_data['pred'][4]
        del test_data
        
        test_data_organ = [infer_post_transforms(args, test_transforms, out_classes, modality="organ")(i) for i in decollate_batch(test_data_organ)]
        test_data_GTV_n = [infer_post_transforms(args, test_transforms, out_classes, modality="GTV_n")(i) for i in decollate_batch(test_data_GTV_n)]
        test_data_GTV_p = [infer_post_transforms(args, test_transforms, out_classes, modality="GTV_p")(i) for i in decollate_batch(test_data_GTV_p)]
        test_data_ctv_63 = [infer_post_transforms(args, test_transforms, out_classes, modality="ctv_63")(i) for i in decollate_batch(test_data_ctv_63)]
        test_data_ctv_70 = [infer_post_transforms(args, test_transforms, out_classes, modality="ctv_70")(i) for i in decollate_batch(test_data_ctv_70)]
