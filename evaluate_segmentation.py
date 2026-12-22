import argparse
import os
import nibabel as nib
import numpy as np
import pandas as pd
import medpy.metric
import time

def traversalDir_FirstDir(path):
    """Gets a sorted list of first-level subdirectories."""
    if not os.path.exists(path):
        return []
    return sorted([name for name in os.listdir(path) if os.path.isdir(os.path.join(path, name))])

def readfile2(path):
    """Finds all .nii.gz or .nii files in a directory, sorted."""
    if not os.path.exists(path):
        return []
    return sorted([f for f in os.listdir(path) if f.lower().endswith(('.nii.gz', '.nii'))])

def calculate_metrics(pred_path, gt_path, num_classes):
    """
    Calculates Dice and ASSD for a single case.

    Args:
        pred_path (str): Path to the prediction NIfTI file.
        gt_path (str): Path to the ground truth NIfTI file.
        num_classes (int): The number of classes (including background).

    Returns:
        tuple: A tuple containing two lists: (dice_scores, assd_scores).
               Scores are for foreground classes only (index 0 is class 1, etc.).
    """
    if not os.path.exists(pred_path) or not os.path.exists(gt_path):
        print("Warning: Skipping metric calculation because a file is missing.")
        print(f"  Pred: {pred_path}")
        print(f"  GT:   {gt_path}")
                                                                              
        return [np.nan] * (num_classes - 1), [np.nan] * (num_classes - 1)

                                                            
    pred_nii = nib.load(pred_path)
    gt_nii = nib.load(gt_path)

    pred_vol = pred_nii.get_fdata().astype(np.int16)
    gt_vol = gt_nii.get_fdata().astype(np.int16)

                                                                            
    voxel_spacing = gt_nii.header.get_zooms()

    dice_scores = []
    assd_scores = []

                                                                  
    for i in range(1, num_classes):
        pred_mask = (pred_vol == i)
        gt_mask = (gt_vol == i)
        
                                                                                
                                                           
        if not np.any(pred_mask) and not np.any(gt_mask):
            dice = 1.0
            assd = 0.0
                                                      
                                                                 
        elif not np.any(pred_mask) or not np.any(gt_mask):
            dice = 0.0
            assd = np.nan                                  
                                          
        else:
            try:
                dice = medpy.metric.dc(pred_mask, gt_mask)
            except:
                dice = 0.0                               
            
            try:
                assd = medpy.metric.assd(pred_mask, gt_mask, voxelspacing=voxel_spacing)
            except RuntimeError:
                                                                                   
                assd = np.nan

        dice_scores.append(dice)
        assd_scores.append(assd)
        
    return dice_scores, assd_scores

                     
parser = argparse.ArgumentParser(description='Calculate evaluation metrics (Dice and ASSD) and save to Excel')
parser.add_argument('--pred', type=str, required=True, help='Root folder of all your prediction images')
parser.add_argument('--root', type=str, required=True, help='Root folder of the ground truth dataset')
parser.add_argument('--save', type=str, default='./compare_validation_moe',
                    help='Directory used to save the evaluation Excel file')
args = parser.parse_args()

                                      
savepath = args.save
os.makedirs(savepath, exist_ok=True)
excel_filename = os.path.basename(os.path.normpath(args.pred)) + "_results.xlsx"
save_excel_path = os.path.join(savepath, excel_filename)

patient_ids = traversalDir_FirstDir(args.pred)
if not patient_ids:
    print(f"Error: No patient subdirectories found in {args.pred}. Exiting.")
    exit()

                                 
                                                                               
results_data = {
    'Organ': [], 'CTV63': [], 'CTV70': [], 'GTVn': [], 'GTVp': []
}

                                                 
tasks = {
    'Organ': {'pred_file_idx': 4, 'gt_folder': 'labelsTs', 'num_classes': 20},
    'GTVn':  {'pred_file_idx': 0, 'gt_folder': 'labelsTs1', 'num_classes': 2},
    'GTVp':  {'pred_file_idx': 1, 'gt_folder': 'labelsTs2', 'num_classes': 2},
    'CTV63': {'pred_file_idx': 2, 'gt_folder': 'labelsTs3', 'num_classes': 2},
    'CTV70': {'pred_file_idx': 3, 'gt_folder': 'labelsTs4', 'num_classes': 2}
}

                              

for i, patient_id in enumerate(patient_ids):
    start_time_total = time.time()
    print(f"--- Processing Patient {i+1}/{len(patient_ids)}: {patient_id} ---")
    start_time_case = time.time()
    
    pred_dir = os.path.join(args.pred, patient_id)
    pred_files = readfile2(pred_dir)

    if len(pred_files) < 5:
        print(f"Warning: Expected at least 5 prediction files in {pred_dir}, found {len(pred_files)}. Skipping this patient.")
        continue

    for task_name, params in tasks.items():
        pred_path = os.path.join(pred_dir, pred_files[params['pred_file_idx']])
        gt_path = os.path.join(args.root, params['gt_folder'], f'{patient_id}.nii.gz')
        
        dice_list, assd_list = calculate_metrics(pred_path, gt_path, params['num_classes'])
        
                                                                             
        row_dict = {'Case': patient_id}
        for cls_idx, (d, a) in enumerate(zip(dice_list, assd_list)):
                                                      
            row_dict[f'Dice_Class_{cls_idx + 1}'] = d
            row_dict[f'ASSD_Class_{cls_idx + 1}'] = a
        
        results_data[task_name].append(row_dict)

    print(f"Time for patient {patient_id}: {time.time() - start_time_case:.2f} seconds")

print(f"\nTotal processing time: {time.time() - start_time_total:.2f} seconds")

                               
print("\n" + "="*20 + " SAVING RESULTS TO EXCEL " + "="*20)
with pd.ExcelWriter(save_excel_path, engine='openpyxl') as writer:
    for task_name, data_list in results_data.items():
        if not data_list:
            print(f"No data to save for sheet: {task_name}")
            continue

        df = pd.DataFrame(data_list)
        
                                                      
        if tasks[task_name]['num_classes'] == 2:
            df = df.rename(columns={'Dice_Class_1': 'Dice_Foreground', 'ASSD_Class_1': 'ASSD_Foreground'})
        
                                                  
                                                                            
        summary = df.describe().loc[['mean', 'std']].rename(index={'mean': 'Average', 'std': 'StdDev'})
        
                                                                                     
        summary_to_append = summary.reset_index()                                          
        summary_to_append = summary_to_append.rename(columns={'index': 'Case'})

                                                             
        df_final = pd.concat([df, summary_to_append], ignore_index=True)

                                            
        df_final.to_excel(writer, sheet_name=f'{task_name}_Results', index=False, float_format="%.4f")
        print(f"Successfully wrote sheet: {task_name}_Results")

print(f"\nEvaluation completed. Results have been successfully saved to:\n{save_excel_path}")
