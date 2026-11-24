import os
from monai.transforms import AsDiscreted, Compose, CropForegroundd, LoadImaged, Orientationd, RandCropByPosNegLabeld, ScaleIntensityRanged, ToTensord, RandAffined, RandShiftIntensityd, EnsureTyped, Invertd, SaveImaged, Activationsd
try:
    from monai.transforms import AddChanneld
except ImportError:
    from monai.transforms import EnsureChannelFirstd as AddChanneld
import numpy as np
import glob

def data_loader(args):
    root_dir = args.root
    dataset = args.dataset
    print('Start to load data from directory: {}'.format(root_dir))
    if dataset == 'feta':
        out_classes = 20
    elif dataset == 'zero':
        out_classes = 20
    elif dataset == 'flare':
        out_classes = 5
    elif dataset == 'amos':
        out_classes = 16
    elif dataset == 'npc':
        out_classes = 13
    if args.mode == 'train':
        train_samples = {}
        valid_samples = {}
        test_samples = {}
        train_img = sorted(glob.glob(os.path.join(root_dir, 'imagesTr_ct', '*.nii.gz')))
        train_samples['images1'] = train_img
        train_img = sorted(glob.glob(os.path.join(root_dir, 'imagesTr_t1', '*.nii.gz')))
        train_samples['images2'] = train_img
        train_img = sorted(glob.glob(os.path.join(root_dir, 'imagesTr_t1c', '*.nii.gz')))
        train_samples['images3'] = train_img
        train_img = sorted(glob.glob(os.path.join(root_dir, 'imagesTr_t2', '*.nii.gz')))
        train_samples['images4'] = train_img
        train_label = sorted(glob.glob(os.path.join(root_dir, 'labelsTr', '*.nii.gz')))
        train_samples['labels'] = train_label
        train_label = sorted(glob.glob(os.path.join(root_dir, 'labelsTr2', '*.nii.gz')))
        train_samples['labels2'] = train_label
        train_label = sorted(glob.glob(os.path.join(root_dir, 'labelsTr3', '*.nii.gz')))
        train_samples['labels3'] = train_label
        train_label = sorted(glob.glob(os.path.join(root_dir, 'labelsTr4', '*.nii.gz')))
        train_samples['labels4'] = train_label
        train_label = sorted(glob.glob(os.path.join(root_dir, 'labelsTr1', '*.nii.gz')))
        train_samples['labels1'] = train_label
        valid_img = sorted(glob.glob(os.path.join(root_dir, 'imagesVal_ct', '*.nii.gz')))
        valid_samples['images1'] = valid_img
        valid_img = sorted(glob.glob(os.path.join(root_dir, 'imagesVal_t1', '*.nii.gz')))
        valid_samples['images2'] = valid_img
        valid_img = sorted(glob.glob(os.path.join(root_dir, 'imagesVal_t1c', '*.nii.gz')))
        valid_samples['images3'] = valid_img
        valid_img = sorted(glob.glob(os.path.join(root_dir, 'imagesVal_t2', '*.nii.gz')))
        valid_samples['images4'] = valid_img
        valid_label = sorted(glob.glob(os.path.join(root_dir, 'labelsVal', '*.nii.gz')))
        valid_samples['labels'] = valid_label
        valid_label = sorted(glob.glob(os.path.join(root_dir, 'labelsVal2', '*.nii.gz')))
        valid_samples['labels2'] = valid_label
        valid_label = sorted(glob.glob(os.path.join(root_dir, 'labelsVal3', '*.nii.gz')))
        valid_samples['labels3'] = valid_label
        valid_label = sorted(glob.glob(os.path.join(root_dir, 'labelsVal4', '*.nii.gz')))
        valid_samples['labels4'] = valid_label
        valid_label = sorted(glob.glob(os.path.join(root_dir, 'labelsVal1', '*.nii.gz')))
        valid_samples['labels1'] = valid_label
        print('Finished loading all training samples from dataset: {}!'.format(dataset))
        print('Number of classes for segmentation: {}'.format(out_classes))
        test_img = sorted(glob.glob(os.path.join(root_dir, 'imagesTs_ct', '*.nii.gz')))
        test_samples['images1'] = test_img
        test_img = sorted(glob.glob(os.path.join(root_dir, 'imagesTs_t1', '*.nii.gz')))
        test_samples['images2'] = test_img
        test_img = sorted(glob.glob(os.path.join(root_dir, 'imagesTs_t1c', '*.nii.gz')))
        test_samples['images3'] = test_img
        test_img = sorted(glob.glob(os.path.join(root_dir, 'imagesTs_t2', '*.nii.gz')))
        test_samples['images4'] = test_img
        test_label = sorted(glob.glob(os.path.join(root_dir, 'labelsTs', '*.nii.gz')))
        test_samples['labels'] = test_label
        test_label = sorted(glob.glob(os.path.join(root_dir, 'labelsTs2', '*.nii.gz')))
        test_samples['labels2'] = test_label
        test_label = sorted(glob.glob(os.path.join(root_dir, 'labelsTs3', '*.nii.gz')))
        test_samples['labels3'] = test_label
        test_label = sorted(glob.glob(os.path.join(root_dir, 'labelsTs4', '*.nii.gz')))
        test_samples['labels4'] = test_label
        test_label = sorted(glob.glob(os.path.join(root_dir, 'labelsTs1', '*.nii.gz')))
        test_samples['labels1'] = test_label
        return (train_samples, valid_samples, test_samples, out_classes)
    elif args.mode == 'test':
        test_samples = {}
        test_img = sorted(glob.glob(os.path.join(root_dir, 'imagesTs_ct', '*.nii.gz')))
        test_samples['image'] = test_img
        test_img = sorted(glob.glob(os.path.join(root_dir, 'imagesTs_t1', '*.nii.gz')))
        test_samples['image2'] = test_img
        test_img = sorted(glob.glob(os.path.join(root_dir, 'imagesTs_t1c', '*.nii.gz')))
        test_samples['image3'] = test_img
        test_img = sorted(glob.glob(os.path.join(root_dir, 'imagesTs_t2', '*.nii.gz')))
        test_samples['image4'] = test_img
        print('Finished loading all inference samples from dataset: {}!'.format(dataset))
        return (test_samples, out_classes)

def data_transforms(args):
    dataset = args.dataset
    if args.mode == 'train':
        crop_samples = args.crop_sample
    else:
        crop_samples = None
    if dataset == 'feta':
        train_transforms = Compose([LoadImaged(keys=['image', 'image2', 'image3', 'image4', 'label', 'label1', 'label2', 'label3', 'label4']), AddChanneld(keys=['image', 'image2', 'image3', 'image4', 'label', 'label1', 'label2', 'label3', 'label4']), Orientationd(keys=['image', 'image2', 'image3', 'image4', 'label', 'label1', 'label2', 'label3', 'label4'], axcodes='RAS'), ScaleIntensityRanged(keys=['image'], a_min=-300, a_max=700, b_min=0.0, b_max=1.0, clip=True), ScaleIntensityRanged(keys=['image2', 'image3', 'image4'], a_min=0, a_max=1000, b_min=0.0, b_max=1.0, clip=True), CropForegroundd(keys=['image', 'image2', 'image3', 'image4', 'label', 'label1', 'label2', 'label3', 'label4'], source_key='image'), RandCropByPosNegLabeld(keys=['image', 'image2', 'image3', 'image4', 'label', 'label1', 'label2', 'label3', 'label4'], label_key='label', spatial_size=(96, 96, 96), pos=1, neg=1, num_samples=crop_samples, image_key='image', image_threshold=0), RandShiftIntensityd(keys=['image', 'image2', 'image3', 'image4'], offsets=0.1, prob=0.5), RandAffined(keys=['image', 'image2', 'image3', 'image4', 'label', 'label1', 'label2', 'label3', 'label4'], mode=('bilinear', 'bilinear', 'bilinear', 'bilinear', 'nearest', 'nearest', 'nearest', 'nearest', 'nearest'), prob=1.0, spatial_size=(96, 96, 96), rotate_range=(0, 0, np.pi / 15), scale_range=(0.1, 0.1, 0.1)), ToTensord(keys=['image', 'image2', 'image3', 'image4', 'label', 'label1', 'label2', 'label3', 'label4'])])
        val_transforms = Compose([LoadImaged(keys=['image', 'image2', 'image3', 'image4', 'label', 'label1', 'label2', 'label3', 'label4']), AddChanneld(keys=['image', 'image2', 'image3', 'image4', 'label', 'label1', 'label2', 'label3', 'label4']), Orientationd(keys=['image', 'image2', 'image3', 'image4', 'label', 'label1', 'label2', 'label3', 'label4'], axcodes='RAS'), ScaleIntensityRanged(keys=['image'], a_min=-300, a_max=700, b_min=0.0, b_max=1.0, clip=True), ScaleIntensityRanged(keys=['image2', 'image3', 'image4'], a_min=0, a_max=1000, b_min=0.0, b_max=1.0, clip=True), CropForegroundd(keys=['image', 'image2', 'image3', 'image4', 'label', 'label1', 'label2', 'label3', 'label4'], source_key='image'), ToTensord(keys=['image', 'image2', 'image3', 'image4', 'label', 'label1', 'label2', 'label3', 'label4'])])
        test_transforms = Compose([LoadImaged(keys=['image', 'image2', 'image3', 'image4', 'label', 'label1', 'label2', 'label3', 'label4']), AddChanneld(keys=['image', 'image2', 'image3', 'image4', 'label', 'label1', 'label2', 'label3', 'label4']), Orientationd(keys=['image', 'image2', 'image3', 'image4', 'label', 'label1', 'label2', 'label3', 'label4'], axcodes='RAS'), ScaleIntensityRanged(keys=['image'], a_min=-300, a_max=700, b_min=0.0, b_max=1.0, clip=True), ScaleIntensityRanged(keys=['image2', 'image3', 'image4'], a_min=0, a_max=1000, b_min=0.0, b_max=1.0, clip=True), CropForegroundd(keys=['image', 'image2', 'image3', 'image4', 'label', 'label1', 'label2', 'label3', 'label4'], source_key='image'), ToTensord(keys=['image', 'image2', 'image3', 'image4', 'label', 'label1', 'label2', 'label3', 'label4'])])
        test_transforms2 = Compose([LoadImaged(keys=['image', 'image2', 'image3', 'image4']), AddChanneld(keys=['image', 'image2', 'image3', 'image4']), Orientationd(keys=['image', 'image2', 'image3', 'image4'], axcodes='RAS'), ScaleIntensityRanged(keys=['image'], a_min=-300, a_max=700, b_min=0.0, b_max=1.0, clip=True), ScaleIntensityRanged(keys=['image2', 'image3', 'image4'], a_min=0, a_max=1000, b_min=0.0, b_max=1.0, clip=True), CropForegroundd(keys=['image', 'image2', 'image3', 'image4'], source_key='image'), ToTensord(keys=['image', 'image2', 'image3', 'image4'])])
    if args.mode == 'train':
        print('Cropping {} sub-volumes for training!'.format(str(crop_samples)))
        print('Performed Data Augmentations for all samples!')
        return (train_transforms, val_transforms, test_transforms)
    elif args.mode == 'test':
        print('Performed transformations for all samples!')
        return test_transforms2
    elif args.mode == 'val2':
        print('Performed transformations for all samples!')
        return test_transforms
    elif args.mode == 'train2':
        print('Performed transformations for all samples!')
        return test_transforms

def infer_post_transforms(args, test_transforms, out_classes, modality=None):
    return Compose([EnsureTyped(keys='pred'), Activationsd(keys='pred', softmax=True), Invertd(keys='pred', transform=test_transforms, orig_keys='image', meta_keys='pred_meta_dict', orig_meta_keys='image_meta_dict', meta_key_postfix='meta_dict', nearest_interp=False, to_tensor=True), AsDiscreted(keys='pred', argmax=True, n_classes=out_classes), SaveImaged(keys='pred', meta_keys='pred_meta_dict', output_dir=args.output, output_postfix=modality, output_ext='.nii.gz', resample=True)])
