import os
import json
import pandas as pd
import numpy as np
from tqdm import tqdm
import cv2
import matplotlib.pyplot as plt
import torch
import torchvision
from PIL import Image
from transformers import Sam3Processor, Sam3Model
import matplotlib.patches as patches
import gc

# ==========================================
# 1. SAM 3.1 MASK GENERATION (UPDATED WITH EXCLUSIONS)
# ==========================================
def generate_sam3_masks(image_path, text_prompt, processor, model, device, exclude_prompt=None, conf_threshold=0.15, mask_threshold=0.5):
    """Generates masks with tunable confidence and negative prompting via Boolean subtraction."""

    if isinstance(image_path, str):
        image = Image.open(image_path).convert("RGB")
    else:
        image = image_path.convert("RGB")

    orig_w, orig_h = image.size

    # --- HELPER: RUN INFERENCE ---
    def _run_inference(prompt_string):
        #gc.collect()
        #if torch.cuda.is_available():
        #   torch.cuda.empty_cache()

        inputs = processor(images=image, text=prompt_string, return_tensors="pt")
        inputs = {k: v.to(torch.float16) if v.dtype == torch.float32 else v for k, v in inputs.items()}
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            device_type = "cuda" if "cuda" in str(device) else "cpu"
            with torch.amp.autocast(device_type=device_type, dtype=torch.float16):
                outputs = model(**inputs)

        results = processor.post_process_instance_segmentation(
            outputs,
            threshold=conf_threshold,
            mask_threshold=mask_threshold,
            target_sizes=[(orig_h, orig_w)]
        )[0]

        return results["masks"].cpu().numpy(), results["scores"].cpu().numpy()

    # 1. Target Masks
    target_masks, target_scores = _run_inference(text_prompt)
    
    if len(target_masks) == 0:
        return target_masks, target_scores

    # 2. Exclusion Subtraction (The Negative Prompt Logic)
    if exclude_prompt is not None:
        exclude_masks, _ = _run_inference(exclude_prompt)
        
        if len(exclude_masks) > 0:
            forbidden_zone = np.any(exclude_masks, axis=0)
            target_masks = target_masks & ~forbidden_zone
            
            valid_indices = [i for i, mask in enumerate(target_masks) if np.sum(mask > 0) > 10]
            target_masks = target_masks[valid_indices]
            target_scores = target_scores[valid_indices]

    return target_masks, target_scores

def generate_sam3_masks_loop(image_path, text_prompt, processor, model, device, exclude_prompt=None, conf_threshold=0.15, mask_threshold=0.5):
    """Generates masks and extracts labels for front/rear classification."""

    # ---> THE FIX: We must define 'image' before the helper function runs! <---
    if isinstance(image_path, str):
        image = Image.open(image_path).convert("RGB")
    else:
        image = image_path.convert("RGB")

    orig_w, orig_h = image.size

    # --- HELPER: RUN INFERENCE ---
    def _run_inference(prompt_string):
        import gc
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Now 'image' perfectly exists for the processor!
        inputs = processor(images=image, text=prompt_string, return_tensors="pt")
        inputs = {k: v.to(torch.float16) if v.dtype == torch.float32 else v for k, v in inputs.items()}
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            device_type = "cuda" if "cuda" in str(device) else "cpu"
            with torch.amp.autocast(device_type=device_type, dtype=torch.float16):
                outputs = model(**inputs)

        results = processor.post_process_instance_segmentation(
            outputs,
            threshold=conf_threshold,
            mask_threshold=mask_threshold,
            target_sizes=[(orig_h, orig_w)]
        )[0]

        # Extract "labels" to handle the front/rear inversion logic
        return results["masks"].cpu().numpy(), results["scores"].cpu().numpy(), results["labels"].cpu().numpy()

    # 1. Target Masks
    target_masks, target_scores, target_labels = _run_inference(text_prompt)
    
    if len(target_masks) == 0:
        return target_masks, target_scores, target_labels

    # 2. Exclusion Subtraction (The Negative Prompt Logic)
    if exclude_prompt is not None:
        exclude_masks, _, _ = _run_inference(exclude_prompt)
        
        if len(exclude_masks) > 0:
            forbidden_zone = np.any(exclude_masks, axis=0)
            target_masks = target_masks & ~forbidden_zone
            
            valid_indices = [i for i, mask in enumerate(target_masks) if np.sum(mask > 0) > 10]
            target_masks = target_masks[valid_indices]
            target_scores = target_scores[valid_indices]
            target_labels = target_labels[valid_indices] # Ensure labels stay synced!

    return target_masks, target_scores, target_labels

# ==========================================
# 2. MATH & ASSOCIATION (OPTIMIZED DISK CACHING)
# ==========================================
def associate_masks_to_boxes(df_2d_boxes, masks, scores, containment_threshold=0.50, min_mask_area=20, mask_save_dir="runs/sam3_masks"):
    """
    Associates masks to boxes. If multiple valid masks exist for one box, 
    it saves EACH mask as a separate file and creates MULTIPLE rows in the DataFrame.
    """
    association_results = []
    
    os.makedirs(mask_save_dir, exist_ok=True)

    for index, row in df_2d_boxes.iterrows():
        cx, cy, w, h = row['center_x'], row['center_y'], row['box_width'], row['box_height']
        xmin, ymin = int(cx - (w / 2)), int(cy - (h / 2))
        xmax, ymax = int(cx + (w / 2)), int(cy + (h / 2))

        cam = row['camera']
        ts = int(row['timestamp'])
        track_id = int(row['track_id'])

        valid_mask_counter = 0 

        for mask, score in zip(masks, scores):
            total_mask_pixels = np.sum(mask > 0)
            
            if total_mask_pixels < min_mask_area:
                continue
                
            y1, y2 = max(0, ymin), min(mask.shape[0], ymax)
            x1, x2 = max(0, xmin), min(mask.shape[1], xmax)

            mask_inside_box = mask[y1:y2, x1:x2]
            pixels_in_box = np.sum(mask_inside_box > 0)
            
            if total_mask_pixels == 0:
                continue

            containment_ratio = pixels_in_box / total_mask_pixels

            if containment_ratio >= containment_threshold:
                prob = containment_ratio * score
                
                mask_filename = f"mask_{cam}_{ts}_{track_id}_part{valid_mask_counter}.npz"
                mask_filepath = os.path.join(mask_save_dir, mask_filename)
                np.savez_compressed(mask_filepath, mask=mask)

                association_results.append({
                    'camera': cam,
                    'track_id': track_id,
                    'timestamp': ts,
                    'object_type': row['object_type'],
                    'sam_confidence': round(prob, 4),
                    'mask_path': mask_filepath
                })
                
                valid_mask_counter += 1

    return pd.DataFrame(association_results)

# ==========================================
# 3. THE PIPELINE ENGINE
# ==========================================
def process_all_valid_images_with_sam(
    camera_dataframes, 
    sync_table,     
    calib_data,
    data_root, 
    processor, 
    model, 
    device, 
    prompt="orange turn signal .",
    exclude_prompt=None,          # <--- ADDED TO ENGINE SIGNATURE
    sam_conf_threshold=0.15,      
    sam_mask_threshold=0.50,      
    containment_threshold=0.50,   
    min_mask_area=20              
):
    print("="*60)
    print(f"🚀 STARTING FULL 360° SAM 3.1 INFERENCE (CAR, VAN, BUS etc)")
    print(f"🎯 Target Prompt: '{prompt}'")
    if exclude_prompt:            # <--- ADDED TERMINAL LOGGING
        print(f"🚫 Exclude Prompt: '{exclude_prompt}'")
    print("="*60)

    # --- STEP A: Process Dictionary into Master DataFrame & Filter Classes ---
    if isinstance(camera_dataframes, dict):
        valid_dfs = []
        for cam, df in camera_dataframes.items():
            if not df.empty:
                df_filtered = df[df['object_type'].isin(['Car', 'Van', 'Truck', 'Bus', 'Trailer', 'E-Scooter', 'Motorcycle'])].copy()
                
                if not df_filtered.empty:
                    if 'camera' not in df_filtered.columns:
                        df_filtered['camera'] = cam
                    valid_dfs.append(df_filtered)
        
        if not valid_dfs:
            print("⚠️ No target vehicle boxes (Car/Van) found in any camera. Exiting pipeline.")
            return pd.DataFrame()
            
        df_2d_boxes = pd.concat(valid_dfs, ignore_index=True)
    else:
        df_2d_boxes = camera_dataframes.copy()
        if not df_2d_boxes.empty and 'object_type' in df_2d_boxes.columns:
            df_2d_boxes = df_2d_boxes[df_2d_boxes['object_type'].isin(['Car', 'Van'])]

    if df_2d_boxes.empty:
        print("⚠️ Master DataFrame is empty after Car/Van filtering. Exiting pipeline.")
        return pd.DataFrame()

    if 'x' in df_2d_boxes.columns and 'center_x' not in df_2d_boxes.columns:
        df_2d_boxes = df_2d_boxes.rename(columns={
            'x': 'center_x', 
            'y': 'center_y', 
            'width': 'box_width', 
            'length': 'box_height'
        })

    # --- STEP B: Inline Native Time-Sync ---
    def get_image_timestamp(row):
        try:
            ts_idx = sync_table['timestamp_nanoseconds'].index(row['timestamp'])
            return int(sync_table[row['camera']][ts_idx][0])
        except (ValueError, IndexError, KeyError):
            return None

    df_2d_boxes['image_associated_timestamp'] = None 
    df_2d_boxes['image_associated_timestamp'] = df_2d_boxes.apply(get_image_timestamp, axis=1)
    
    df_2d_boxes = df_2d_boxes.dropna(subset=['image_associated_timestamp'])
    
    if df_2d_boxes.empty:
        print("⚠️ Synchronization failed. No matching image timestamps found. Exiting.")
        return pd.DataFrame()
        
    df_2d_boxes['image_associated_timestamp'] = df_2d_boxes['image_associated_timestamp'].astype(int)

    # --- STEP C: SAM Execution ---
    all_associations = []
    
    unique_images = df_2d_boxes[['camera', 'timestamp', 'image_associated_timestamp']].drop_duplicates()
    
    for index, row in tqdm(unique_images.iterrows(), total=len(unique_images), desc="Processing Images"):
        cam = row['camera']
        master_ts = row['timestamp']
        img_time = row['image_associated_timestamp'] 
        
        image_path = os.path.join(data_root, cam, f"{img_time}.jpg") 
        
        if not os.path.exists(image_path): 
            continue 

        raw_img = cv2.imread(image_path)
        if raw_img is None:
            continue
        img_rgb = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
        
        undistort_function = calib_data['cameras'][cam]['undistort_function']
        flat_img = undistort_function(img_rgb)
        
        pil_image = Image.fromarray(flat_img)

        masks, scores = generate_sam3_masks(
            image_path=pil_image, 
            text_prompt=prompt, 
            exclude_prompt=exclude_prompt,   # <--- PIPED IT DOWN TO THE INFERENCE FUNCTION
            processor=processor, 
            model=model, 
            device=device, 
            conf_threshold=sam_conf_threshold, 
            mask_threshold=sam_mask_threshold
        )

        df_cars_in_image = df_2d_boxes[(df_2d_boxes['camera'] == cam) & (df_2d_boxes['timestamp'] == master_ts)]

        if len(masks) > 0:
            df_verified = associate_masks_to_boxes(
                df_2d_boxes=df_cars_in_image, 
                masks=masks, 
                scores=scores,
                containment_threshold=containment_threshold, 
                min_mask_area=min_mask_area
            )
            
            if not df_verified.empty:
                tqdm.write(f"✅ [{cam} | {img_time}] SUCCESS: Associated {len(df_verified)} mask(s)!")
                all_associations.append(df_verified)

    if all_associations:
        df_final_master = pd.concat(all_associations, ignore_index=True)
        df_final_master = df_final_master.sort_values(by=['timestamp', 'camera', 'track_id']).reset_index(drop=True)
        print("\n🎉 PIPELINE COMPLETE!")
        return df_final_master
    else:
        print("\n⚠️ PIPELINE COMPLETE: No matches found.")
        return pd.DataFrame()