                       
"""
Created on Sat Jul  3 11:06:19 2021

@author: leeh43
"""

from monai.utils import set_determinism
from monai.transforms import AsDiscrete
from networks.fusion_sparse3 import UNet3D_Robust_dual_sparse3
from networks.uxnet import UXNET_mutil_encode
from networks.unetrpp import UNETRPP4E2D
from networks.unet_dual_decoder import UNetDualDecoder
from networks.segdino import SegDINO3DComparison
from networks.serp_mamba import SerpMamba3DComparison
from networks.multitask_adapter import MultiTaskOutputAdapter
from networks.swin_unetr import SwinUNETR
from gradient_surgery import robust_hierarchical_surgery
from monai.metrics import DiceMetric
from monai.losses import DiceCELoss
from monai.inferers import sliding_window_inference
from monai.data import CacheDataset, DataLoader, decollate_batch
import torch
from torch.utils.tensorboard import SummaryWriter
from data_transforms import data_loader, data_transforms
import os
import numpy as np
import random
from tqdm import tqdm
import argparse

parser = argparse.ArgumentParser(description='3D UX-Net hyperparameters for medical image segmentation')
                
parser.add_argument('--root', type=str, default='', help='Root folder of all your images and labels')
parser.add_argument('--output', type=str, default='', help='Output folder for both tensorboard and the best model')
parser.add_argument('--dataset', type=str, default='flare', help='Datasets: {feta, flare, amos}, Fyi: You can add your dataset here')

                              
parser.add_argument(
    '--network',
    type=str,
    default='3DUXNET',
    choices=['unet2', 'fusion_dual_sparse3', 'segdino', 'serp_mamba', '3DUXNET', 'SwinUNETR', 'UNETR2'],
    help='Network model',
)
parser.add_argument('--mode', type=str, default='train', help='Training or testing mode')
parser.add_argument('--pretrain', default=False, help='Have pretrained weights or not')
parser.add_argument('--pretrained_weights', default='', help='Path of pretrained weights')
parser.add_argument(
    '--disable_modality_dropout',
    action='store_true',
    help='Disable random modality dropout for robust multimodal networks',
)
parser.add_argument('--batch_size', type=int, default='1', help='Batch size for subject input')
parser.add_argument('--crop_sample', type=int, default='2', help='Number of cropped sub-volumes for each subject')
parser.add_argument('--lr', type=float, default=0.0001, help='Learning rate for training')
parser.add_argument('--optim', type=str, default='AdamW', help='Optimizer types: Adam / AdamW')
parser.add_argument('--max_iter', type=int, default=40000, help='Maximum iteration steps for training')
parser.add_argument('--eval_step', type=int, default=500, help='Per steps to perform validation')
parser.add_argument('--seed', type=int, default=0, help='Random seed for reproducible training')
parser.add_argument(
    '--stage',
    type=str,
    choices=['stage1', 'stage2'],
    default='stage1',
    help='stage1: ordinary backpropagation; stage2: MGDA+CAGrad hierarchical surgery',
)
parser.add_argument(
    '--surgery_c',
    type=float,
    default=0.4,
    help='CAGrad radius used by stage2',
)

                   
parser.add_argument('--gpu', type=str, default='0', help='your GPU number')
parser.add_argument('--cache_rate', type=float, default=0.1, help='Cache rate to cache your dataset into GPUs')
parser.add_argument('--num_workers', type=int, default=2, help='Number of workers')


args = parser.parse_args()


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2 ** 32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def seed_everything(seed):
    os.environ['PYTHONHASHSEED'] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    set_determinism(seed=seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
seed_everything(args.seed)

print('Used GPU: {}'.format(args.gpu))

train_samples, valid_samples,test_sample, out_classes = data_loader(args)

train_files = [
    {"image": image_name1,"image2": image_name2,"image3": image_name3,"image4": image_name4, "label": label_name, "label1": label_name1,"label2": label_name2,"label3": label_name3,"label4": label_name4}
    for image_name1,image_name2,image_name3,image_name4, label_name,label_name1,label_name2,label_name3,label_name4 in zip(train_samples['images1'],train_samples['images2'],train_samples['images3'],train_samples['images4'], train_samples['labels'], train_samples['labels1'],train_samples['labels2'],train_samples['labels3'],train_samples['labels4'])
]

val_files = [
    {"image": image_name1,"image2": image_name2,"image3": image_name3,"image4": image_name4, "label": label_name, "label1": label_name1,"label2": label_name2,"label3": label_name3,"label4": label_name4}
    for image_name1,image_name2,image_name3,image_name4, label_name,label_name1,label_name2,label_name3,label_name4 in zip(valid_samples['images1'],valid_samples['images2'],valid_samples['images3'],valid_samples['images4'], valid_samples['labels'], valid_samples['labels1'],valid_samples['labels2'],valid_samples['labels3'],valid_samples['labels4'])
]

test_files = [
    {"image": image_name1,"image2": image_name2,"image3": image_name3,"image4": image_name4, "label": label_name, "label1": label_name1,"label2": label_name2,"label3": label_name3,"label4": label_name4}
    for image_name1,image_name2,image_name3,image_name4, label_name,label_name1,label_name2,label_name3,label_name4 in zip(test_sample['images1'],test_sample['images2'],test_sample['images3'],test_sample['images4'], test_sample['labels'], test_sample['labels1'],test_sample['labels2'],test_sample['labels3'],test_sample['labels4'])
]


train_transforms, val_transforms ,test_transforms = data_transforms(args)

                      
print('Start caching datasets!')
train_ds = CacheDataset(
    data=train_files, transform=train_transforms,
    cache_rate=args.cache_rate, num_workers=args.num_workers)
train_generator = torch.Generator()
train_generator.manual_seed(args.seed)
train_loader = DataLoader(
    train_ds,
    batch_size=args.batch_size,
    shuffle=True,
    num_workers=args.num_workers,
    pin_memory=True,
    worker_init_fn=seed_worker,
    generator=train_generator,
)

                                  
val_ds = CacheDataset(
    data=val_files, transform=val_transforms, cache_rate=args.cache_rate, num_workers=args.num_workers)
val_generator = torch.Generator()
val_generator.manual_seed(args.seed)
val_loader = DataLoader(
    val_ds,
    batch_size=1,
    num_workers=args.num_workers,
    worker_init_fn=seed_worker,
    generator=val_generator,
)
test_ds = CacheDataset(
    data=test_files, transform=test_transforms, cache_rate=args.cache_rate, num_workers=args.num_workers)
test_generator = torch.Generator()
test_generator.manual_seed(args.seed)
test_loader = DataLoader(
    test_ds,
    batch_size=1,
    num_workers=args.num_workers,
    worker_init_fn=seed_worker,
    generator=test_generator,
)

                            
device = torch.device("cuda:0")
if args.network == 'unet2':
    model = UNetDualDecoder(img_ch=4, output_ch=1).cuda()
elif args.network == 'fusion_dual_sparse3':
    model = UNet3D_Robust_dual_sparse3(in_modalities=4).cuda()
elif args.network == 'segdino':
    model = SegDINO3DComparison(in_modalities=4).cuda()
elif args.network == 'serp_mamba':
    model = SerpMamba3DComparison(in_modalities=4).cuda()
elif args.network == '3DUXNET':
    model = UXNET_mutil_encode(
        in_chans=1,
        out_chans=out_classes,
        depths=[2, 2, 2, 2],
        feat_size=[32, 64, 128, 256],
        drop_path_rate=0,
        layer_scale_init_value=1e-6,
        spatial_dims=3,
    ).cuda()
elif args.network == 'SwinUNETR':
    model = MultiTaskOutputAdapter(
        SwinUNETR(img_size=(96, 96, 96), in_channels=4, out_channels=out_classes, feature_size=48),
        feature_channels=out_classes,
        organ_channels=out_classes,
    ).cuda()
elif args.network == 'UNETR2':
    model = UNETRPP4E2D(
        in_channels=4,
        out_channels=out_classes,
        img_size=(96, 96, 96),
        feature_size=16,
        num_heads=4,
    ).cuda()


if args.disable_modality_dropout:
    if not hasattr(model, 'enable_robust_training'):
        raise ValueError(
            '--disable_modality_dropout is only supported by robust multimodal networks'
        )
    model.enable_robust_training = False
    print('Random modality dropout: disabled')

print('Chosen Network Architecture: {}'.format(args.network))

if args.pretrain == 'True':
    print('Pretrained weight is found! Start to load weight from: {}'.format(args.pretrained_weights))
    model.load_state_dict(torch.load(args.pretrained_weights), strict=False)

                    
loss_function = DiceCELoss(to_onehot_y=True, softmax=True)

print('Loss for training: {}'.format('DiceCELoss'))
if args.optim == 'AdamW':
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
elif args.optim == 'Adam':
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
print('Optimizer for training: {}, learning rate: {}'.format(args.optim, args.lr))



root_dir = os.path.join(args.output)
if os.path.exists(root_dir) == False:
    os.makedirs(root_dir)
    
t_dir = os.path.join(root_dir, 'tensorboard')
if os.path.exists(t_dir) == False:
    os.makedirs(t_dir)
writer = SummaryWriter(log_dir=t_dir)

def validation(epoch_iterator_val):
    model.eval()
    dice_vals = list()
    dice_vals1 = list()
    dice_vals2 = list()
    dice_vals3 = list()
    dice_vals4 = list()
    with torch.no_grad():
        for step, batch in enumerate(epoch_iterator_val):
            torch.cuda.empty_cache()
            model.zero_grad()
            x1,x2,x3,x4, val_labels, val_labels1,val_labels2,val_labels3,val_labels4 = (batch["image"].cuda(),batch["image2"].cuda(),batch["image3"].cuda(),batch["image4"].cuda(),batch["label"].cuda(),batch["label1"].cuda(),batch["label2"].cuda(),batch["label3"].cuda(),batch["label4"].cuda())
            val_inputs = torch.cat((x1,x2,x3,x4),dim=1)
            del x1,x2,x3,x4
            torch.cuda.empty_cache()
            val_outputs = sliding_window_inference(val_inputs, (96, 96, 96), 1, model)
            del val_inputs
            torch.cuda.empty_cache()
            val_labels_list = decollate_batch(val_labels)
            val_labels_convert = [
                post_label(val_label_tensor) for val_label_tensor in val_labels_list
            ]
            val_outputs_list = decollate_batch(val_outputs[0].detach())
            val_output_convert = [
                post_pred(val_pred_tensor) for val_pred_tensor in val_outputs_list
            ]
            dice_metric(y_pred=val_output_convert, y=val_labels_convert)
            dice = dice_metric.aggregate().item()
            dice_vals.append(dice)
            
            dice_metric.reset()
            
            val_labels_list = decollate_batch(val_labels1)
            val_labels_convert = [
                post_label(val_label_tensor) for val_label_tensor in val_labels_list
            ]
            val_outputs_list = decollate_batch(val_outputs[1].detach())
            val_output_convert = [
                post_pred(val_pred_tensor) for val_pred_tensor in val_outputs_list
            ]
            dice_metric1(y_pred=val_output_convert, y=val_labels_convert)
            dice1 = dice_metric1.aggregate().item()
            dice_vals1.append(dice1)
            
            dice_metric1.reset()


            torch.cuda.empty_cache()
            val_labels_list = decollate_batch(val_labels2.detach())
            val_labels_convert = [
                post_label(val_label_tensor) for val_label_tensor in val_labels_list
            ]
            val_outputs_list = decollate_batch(val_outputs[2].detach())
            val_output_convert = [
                post_pred(val_pred_tensor) for val_pred_tensor in val_outputs_list
            ]
            dice_metric2(y_pred=val_output_convert, y=val_labels_convert)
            dice2 = dice_metric2.aggregate().item()
            dice_vals2.append(dice2)
            
            dice_metric2.reset()
            torch.cuda.empty_cache()
            val_labels_list = decollate_batch(val_labels3.detach())
            val_labels_convert = [
                post_label(val_label_tensor) for val_label_tensor in val_labels_list
            ]
            val_outputs_list = decollate_batch(val_outputs[3])
            val_output_convert = [
                post_pred(val_pred_tensor) for val_pred_tensor in val_outputs_list
            ]
            dice_metric3(y_pred=val_output_convert, y=val_labels_convert)
            dice3 = dice_metric3.aggregate().item()
            dice_vals3.append(dice3)
            
            dice_metric3.reset()
            torch.cuda.empty_cache()
            val_labels_list = decollate_batch(val_labels4)
            val_labels_convert = [
                post_label(val_label_tensor) for val_label_tensor in val_labels_list
            ]
            val_outputs_list = decollate_batch(val_outputs[4])
            val_output_convert = [
                post_pred(val_pred_tensor) for val_pred_tensor in val_outputs_list
            ]
            dice_metric4(y_pred=val_output_convert, y=val_labels_convert)
            dice4 = dice_metric4.aggregate().item()
            dice_vals4.append(dice4)
            
            dice_metric4.reset()
            torch.cuda.empty_cache()
            epoch_iterator_val.set_description(
                "Validate (%d / %d Steps) (dice=%2.5f)(dice=%2.5f)(dice=%2.5f)(dice=%2.5f)(dice=%2.5f)" % (global_step, 10.0, dice, dice1,dice2,dice3,dice4)
            )
        dice_metric.reset()
        dice_metric1.reset()
        dice_metric2.reset()
        dice_metric3.reset()
        dice_metric4.reset()
    mean_dice_val = np.mean(dice_vals)
    mean_dice_val1 = np.mean(dice_vals1)
    mean_dice_val2 = np.mean(dice_vals2)
    mean_dice_val3 = np.mean(dice_vals3)
    mean_dice_val4 = np.mean(dice_vals4)
    writer.add_scalar('Validation organ Segmentation Loss', mean_dice_val, global_step)
    writer.add_scalar('Validation GTV_n Segmentation Loss', mean_dice_val1, global_step)
    writer.add_scalar('Validation GTV_p Segmentation Loss', mean_dice_val2, global_step)
    writer.add_scalar('Validation CTV63 Segmentation Loss', mean_dice_val3, global_step)
    writer.add_scalar('Validation CTV70 Segmentation Loss',mean_dice_val4, global_step)
    return mean_dice_val,mean_dice_val1,mean_dice_val2,mean_dice_val3,mean_dice_val4

def test(epoch_iterator_test):
    model.eval()
    dice_vals = list()
    dice_vals1 = list()
    dice_vals2 = list()
    dice_vals3 = list()
    dice_vals4 = list()
    with torch.no_grad():
        for step, batch in enumerate(epoch_iterator_test):
            torch.cuda.empty_cache()
            model.zero_grad()
            x1,x2,x3,x4, val_labels, val_labels1,val_labels2,val_labels3,val_labels4, = (batch["image"].cuda(),batch["image2"].cuda(),batch["image3"].cuda(),batch["image4"].cuda(),batch["label"].cuda(),batch["label1"].cuda(),batch["label2"].cuda(),batch["label3"].cuda(),batch["label4"].cuda())
            val_inputs = torch.cat((x1,x2,x3,x4),dim=1)
            del x1,x2,x3,x4
            torch.cuda.empty_cache()
            val_outputs = sliding_window_inference(val_inputs, (96, 96, 96), 1, model)
            del val_inputs
            torch.cuda.empty_cache()
            val_labels_list = decollate_batch(val_labels)
            val_labels_convert = [
                post_label(val_label_tensor) for val_label_tensor in val_labels_list
            ]
            val_outputs_list = decollate_batch(val_outputs[0].detach())
            val_output_convert = [
                post_pred(val_pred_tensor) for val_pred_tensor in val_outputs_list
            ]
            dice_metric(y_pred=val_output_convert, y=val_labels_convert)
            dice = dice_metric.aggregate().item()
            dice_vals.append(dice)
            
            dice_metric.reset()
            
            val_labels_list = decollate_batch(val_labels1)
            val_labels_convert = [
                post_label(val_label_tensor) for val_label_tensor in val_labels_list
            ]
            val_outputs_list = decollate_batch(val_outputs[1].detach())
            val_output_convert = [
                post_pred(val_pred_tensor) for val_pred_tensor in val_outputs_list
            ]
            dice_metric1(y_pred=val_output_convert, y=val_labels_convert)
            dice1 = dice_metric1.aggregate().item()
            dice_vals1.append(dice1)
            
            dice_metric1.reset()


            torch.cuda.empty_cache()
            val_labels_list = decollate_batch(val_labels2.detach())
            val_labels_convert = [
                post_label(val_label_tensor) for val_label_tensor in val_labels_list
            ]
            val_outputs_list = decollate_batch(val_outputs[2].detach())
            val_output_convert = [
                post_pred(val_pred_tensor) for val_pred_tensor in val_outputs_list
            ]
            dice_metric2(y_pred=val_output_convert, y=val_labels_convert)
            dice2 = dice_metric2.aggregate().item()
            dice_vals2.append(dice2)
            
            dice_metric2.reset()
            torch.cuda.empty_cache()
            val_labels_list = decollate_batch(val_labels3.detach())
            val_labels_convert = [
                post_label(val_label_tensor) for val_label_tensor in val_labels_list
            ]
            val_outputs_list = decollate_batch(val_outputs[3])
            val_output_convert = [
                post_pred(val_pred_tensor) for val_pred_tensor in val_outputs_list
            ]
            dice_metric3(y_pred=val_output_convert, y=val_labels_convert)
            dice3 = dice_metric3.aggregate().item()
            dice_vals3.append(dice3)
            
            dice_metric3.reset()
            torch.cuda.empty_cache()
            val_labels_list = decollate_batch(val_labels4)
            val_labels_convert = [
                post_label(val_label_tensor) for val_label_tensor in val_labels_list
            ]
            val_outputs_list = decollate_batch(val_outputs[4])
            val_output_convert = [
                post_pred(val_pred_tensor) for val_pred_tensor in val_outputs_list
            ]
            dice_metric4(y_pred=val_output_convert, y=val_labels_convert)
            dice4 = dice_metric4.aggregate().item()
            dice_vals4.append(dice4)
            
            dice_metric4.reset()
            torch.cuda.empty_cache()

            epoch_iterator_test.set_description(
                "test (%d / %d Steps) (dice=%2.5f)(dice=%2.5f)(dice=%2.5f)(dice=%2.5f)(dice=%2.5f)" % (global_step, 10.0, dice, dice1,dice2,dice3,dice4)
            )
        dice_metric.reset()
        dice_metric1.reset()
        dice_metric2.reset()
        dice_metric3.reset()
        dice_metric4.reset()
    mean_dice_val = np.mean(dice_vals)
    mean_dice_val1 = np.mean(dice_vals1)
    mean_dice_val2 = np.mean(dice_vals2)
    mean_dice_val3 = np.mean(dice_vals3)
    mean_dice_val4 = np.mean(dice_vals4)
    writer.add_scalar('test organ Segmentation Loss', mean_dice_val, global_step)
    writer.add_scalar('test GTV_n Segmentation Loss', mean_dice_val1, global_step)
    writer.add_scalar('test GTV_p Segmentation Loss', mean_dice_val2, global_step)
    writer.add_scalar('test CTV63 Segmentation Loss', mean_dice_val3, global_step)
    writer.add_scalar('test CTV70 Segmentation Loss',mean_dice_val4, global_step)
    return mean_dice_val,mean_dice_val1,mean_dice_val2,mean_dice_val3,mean_dice_val4



def train(global_step, train_loader, dice_val_best, global_step_best):
    epoch_iterator = tqdm(
        train_loader, desc="Training (X / X Steps) (loss=X.X)", dynamic_ncols=True
    )
    for batch in epoch_iterator:
        model.train()
        x1,x2,x3,x4, y,y1,y2,y3,y4 = (batch["image"].cuda(),batch["image2"].cuda(),batch["image3"].cuda(),batch["image4"].cuda(),batch["label"].cuda(),batch["label1"].cuda(),batch["label2"].cuda(),batch["label3"].cuda(),batch["label4"].cuda())
        torch.cuda.empty_cache()
        val_inputs = torch.cat((x1,x2,x3,x4),dim=1)
        
        logit_map,logit_map1,logit_map2,logit_map3,logit_map4 = model(val_inputs)

        loss_organ = loss_function(logit_map,y)
        loss_gtv_n = loss_function(logit_map1, y1)
        loss_gtv_p = loss_function(logit_map2, y2)
        loss_ctv63 = loss_function(logit_map3, y3)
        loss_ctv70 = loss_function(logit_map4, y4)
        loss = loss_gtv_n + loss_gtv_p + loss_ctv63 + loss_ctv70 + loss_organ
        if args.stage == 'stage1':
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
        else:
            loss_tumor_dict = {
                'gtvp': loss_gtv_p,
                'ctv70': loss_ctv70,
                'gtvn': loss_gtv_n,
                'ctv63': loss_ctv63,
            }
            robust_hierarchical_surgery(
                model=model,
                loss_organ=loss_organ,
                loss_tumor_dict=loss_tumor_dict,
                optimizer=optimizer,
                c=args.surgery_c,
                tumor_inter_mode='mgda',
            )

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        epoch_iterator.set_description(
            "Training (%d / %d Steps) (loss=%2.5f)" % (global_step, max_iterations, loss)
        )
        writer.add_scalar('Training Organ Segmentation Loss', loss_organ.data, global_step)
        writer.add_scalar('Training GTV_p Segmentation Loss', loss_gtv_p.data, global_step)
        writer.add_scalar('Training GTV_n Segmentation Loss', loss_gtv_n.data, global_step)
        writer.add_scalar('Training CTV63 Segmentation Loss', loss_ctv63.data, global_step)
        writer.add_scalar('Training CTV70 Segmentation Loss', loss_ctv70.data, global_step)
        writer.add_scalar('Training Segmentation total Loss', loss.data, global_step)
        del loss,logit_map,logit_map2,logit_map3,logit_map4, y,y1,y2,y3,x1,x2,x3,x4,loss_organ,loss_gtv_p,loss_gtv_n,loss_ctv63,loss_ctv70
        if (
            global_step % eval_num == 0 and global_step != 0
        ) or global_step == max_iterations:
            epoch_iterator_val = tqdm(
                val_loader, desc="val (X / X Steps) (dice=X.X)", dynamic_ncols=True
            )
            dice_val,dice_val1,dice_val2,dice_val3,dice_val4 = test(epoch_iterator_val)
            dice_val_avg = (dice_val+dice_val1+dice_val2+dice_val3+dice_val4)/5
            if dice_val_avg > dice_val_best:
                dice_val_best = dice_val_avg
                global_step_best = global_step
                torch.save(
                    model.state_dict(), os.path.join(root_dir, "best_metric_model.pth")
                )
                print(
                    "Model Was Saved ! Current Best Avg. Dice: {} Current Avg. Dice:{}, {},{},{},{},{}".format(
                        dice_val_best,dice_val_avg, dice_val, dice_val1,dice_val2,dice_val3,dice_val4
                    )
                )
                print(
                    "Model Was Saved ! Current Best Avg. Dice: {} Current Avg. Dice:{}, {},{},{},{},{}".format(
                        dice_val_best,dice_val_avg, dice_val, dice_val1,dice_val2,dice_val3,dice_val4
                    ),file=write_txt
                )
            else:
                print(
                    "Model Was no Saved ! Current Best Avg. Dice: {} Current Avg. Dice:{}, {},{},{},{},{}".format(
                        dice_val_best,dice_val_avg, dice_val, dice_val1,dice_val2,dice_val3,dice_val4
                    )
                )
                print(
                    "Model Was no Saved ! Current Best Avg. Dice: {} Current Avg. Dice:{}, {},{},{},{},{}".format(
                        dice_val_best,dice_val_avg, dice_val, dice_val1,dice_val2,dice_val3,dice_val4
                    ),file=write_txt
                )
            
            torch.save(
                    model.state_dict(), os.path.join(root_dir, "last_epoch_model.pth")
                )
        if global_step == max_iterations:
            model.load_state_dict(torch.load(os.path.join(root_dir, "best_metric_model.pth")))
            epoch_iterator_test = tqdm(
                test_loader, desc="test (X / X Steps) (dice=X.X)", dynamic_ncols=True
            )
            dice_val,dice_val1,dice_val2,dice_val3,dice_val4 = test(epoch_iterator_test)
            print( "Current best test Dice: {},{},{},{},{}".format(
                     dice_val, dice_val1,dice_val2,dice_val3,dice_val4
                    ),file=write_txt
                )
        global_step += 1
    return global_step, dice_val_best, global_step_best


max_iterations = args.max_iter
print('Maximum Iterations for training: {}'.format(str(args.max_iter)))
eval_num = args.eval_step
post_label = AsDiscrete(to_onehot=out_classes)
post_pred = AsDiscrete(argmax=True, to_onehot=out_classes)
dice_metric = DiceMetric(include_background=True, reduction="mean", get_not_nans=False)
dice_metric1 = DiceMetric(include_background=True, reduction="mean", get_not_nans=False)
dice_metric2 = DiceMetric(include_background=True, reduction="mean", get_not_nans=False)
dice_metric3 = DiceMetric(include_background=True, reduction="mean", get_not_nans=False)
dice_metric4 = DiceMetric(include_background=True, reduction="mean", get_not_nans=False)
global_step = 1
dice_val_best = 0.0
global_step_best = 0
write_txt = open(args.output+"/text.txt", "a")
while global_step < max_iterations:
    global_step, dice_val_best, global_step_best = train(
        global_step, train_loader, dice_val_best, global_step_best
    )


