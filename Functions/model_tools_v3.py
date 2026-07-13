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
import math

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



# ==========================================
# 2. MATH & ASSOCIATION (OPTIMIZED 3D GEOMETRY)
# ==========================================

def associate_masks_to_boxes(
    df_2d_boxes, 
    masks, 
    scores, 
    amber_stats=None,    # <--- ADDED
    color_stats=None,    # <--- ADDED
    containment_threshold=0.50, 
    min_mask_area=20, 
    mask_save_dir="runs/sam3_masks", 
    save_masks=False
):
    association_results = []
    if save_masks:
        os.makedirs(mask_save_dir, exist_ok=True)
    
    track_mask_counters = {row['track_id']: 0 for _, row in df_2d_boxes.iterrows()}

    yaw_col = 'yaw_3d'            
    min_ratio_parallel, max_ratio_parallel = 0.01, 0.30
    min_ratio_perp, max_ratio_perp = 0.001, 0.05
    side_cameras = ['left_camera', 'right_camera']

    # Failsafe if run without stats
    if amber_stats is None: amber_stats = [(0, 0)] * len(masks)
    if color_stats is None: color_stats = [(0, 0, 0)] * len(masks)

    # Zip the new stats alongside the masks and scores
    for mask, score, a_stats, c_stats in zip(masks, scores, amber_stats, color_stats):
        total_mask_pixels = np.sum(mask > 0)
        if total_mask_pixels < min_mask_area:
            continue
            
        candidate_boxes = []

        for index, row in df_2d_boxes.iterrows():
            cx, cy, w, h = row['center_x'], row['center_y'], row['box_width'], row['box_height']
            xmin, ymin = int(cx - (w / 2)), int(cy - (h / 2))
            xmax, ymax = int(cx + (w / 2)), int(cy + (h / 2))

            cam = row['camera']
            track_id = int(row['track_id'])

            y1, y2 = max(0, ymin), min(mask.shape[0], ymax)
            x1, x2 = max(0, xmin), min(mask.shape[1], xmax)

            mask_inside_box = mask[y1:y2, x1:x2]
            pixels_in_box = np.sum(mask_inside_box > 0)

            if pixels_in_box == 0:
                continue

            containment_ratio = pixels_in_box / total_mask_pixels
            box_area = w * h
            area_ratio = total_mask_pixels / box_area if box_area > 0 else 0

            if cam in side_cameras:
                true_depth = abs(row['x_3d']) if 'x_3d' in row and not pd.isna(row['x_3d']) else float('inf')
            else:
                true_depth = abs(row['y_3d']) if 'y_3d' in row and not pd.isna(row['y_3d']) else float('inf')

            yaw = row[yaw_col] if yaw_col in row and not pd.isna(row[yaw_col]) else 0.0
            
            if cam in side_cameras:
                perp_factor = abs(math.sin(yaw))
            else:
                perp_factor = abs(math.cos(yaw))
                
            dynamic_min_ratio = min_ratio_parallel * (1 - perp_factor) + min_ratio_perp * perp_factor
            dynamic_max_ratio = max_ratio_parallel * (1 - perp_factor) + max_ratio_perp * perp_factor

            if containment_ratio >= containment_threshold:
                if dynamic_min_ratio <= area_ratio <= dynamic_max_ratio:
                    candidate_boxes.append({
                        'row': row,
                        'containment': containment_ratio,
                        'true_depth': true_depth
                    })

        if candidate_boxes:
            candidate_boxes.sort(key=lambda x: (-x['containment'], x['true_depth']))
            winning_candidate = candidate_boxes[0]
            best_box_row = winning_candidate['row']
            
            cam = best_box_row['camera']
            ts = int(best_box_row['timestamp'])
            track_id = int(best_box_row['track_id'])
            
            part_num = track_mask_counters[track_id]
            track_mask_counters[track_id] += 1
            
            y_coords, x_coords = np.nonzero(mask)
            mask_cx = np.mean(x_coords) if len(x_coords) > 0 else None
            mask_cy = np.mean(y_coords) if len(y_coords) > 0 else None
            
            mask_filepath = None
            if save_masks:
                mask_filename = f"mask_{cam}_{ts}_{track_id}_part{part_num}.npz"
                mask_filepath = os.path.join(mask_save_dir, mask_filename)
                np.savez_compressed(mask_filepath, mask=mask)

            prob = winning_candidate['containment'] * score
            
            association_results.append({
                'camera': cam,
                'track_id': track_id,
                'part_id': f"part{part_num}",
                'timestamp': ts,
                'object_type': best_box_row['object_type'],
                'sam_confidence': round(prob, 4),
                'mask_centroid_x': mask_cx,   
                'mask_centroid_y': mask_cy,
                'pixel_total_and_amber': a_stats, # <--- Added Tuple (Total, Amber)
                'mask_avg_hsv': c_stats,          # <--- Added Tuple (H, S, V)
                'mask_path': mask_filepath
            })

    return pd.DataFrame(association_results)

# ==========================================
# 3. THE PIPELINE ENGINE
# ==========================================

import cv2
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from PIL import Image

def process_all_valid_images_with_sam(
    camera_dataframes, 
    sync_table,     
    calib_data,
    data_root, 
    processor, 
    model, 
    device, 
    prompt="orange turn signal .",
    exclude_prompt=None,          
    sam_conf_threshold=0.15,      
    sam_mask_threshold=0.50,      
    containment_threshold=0.50,   
    min_mask_area=20,
    amber_lower_hsv=(10, 100, 100),  
    amber_upper_hsv=(25, 255, 255),  
    save_masks=False,
    target_object_types=['Car', 'Van', 'Truck', 'Bus', 'Trailer', 'E-Scooter', 'Motorcycle'] 
):
    print("="*60)
    print(f"🚀 STARTING FULL 360° SAM 3.1 INFERENCE")
    print(f"🎯 Target Prompt: '{prompt}'")
    print(f"📦 Target Objects: {target_object_types}") # Log the specific targets being used
    if exclude_prompt:            
        print(f"🚫 Exclude Prompt: '{exclude_prompt}'")
    if not save_masks:
        print(f"⚡ I/O Bypass Active: Masks will not be saved to disk (Centroids only)")
    print("="*60)

    # --- STEP A: Process Dictionary into Master DataFrame & Filter Classes ---
    if isinstance(camera_dataframes, dict):
        valid_dfs = []
        for cam, df in camera_dataframes.items():
            if not df.empty:
                # 🚨 CHANGED: Filter using the dynamic target_object_types list
                df_filtered = df[df['object_type'].isin(target_object_types)].copy()
                if not df_filtered.empty:
                    if 'camera' not in df_filtered.columns:
                        df_filtered['camera'] = cam
                    valid_dfs.append(df_filtered)
        
        if not valid_dfs:
            print(f"⚠️ No target boxes ({', '.join(target_object_types[:2])}...) found. Exiting pipeline.")
            return pd.DataFrame()
            
        df_2d_boxes = pd.concat(valid_dfs, ignore_index=True)
    else:
        df_2d_boxes = camera_dataframes.copy()
        if not df_2d_boxes.empty and 'object_type' in df_2d_boxes.columns:
            # 🚨 CHANGED: Filter the standalone dataframe dynamically
            df_2d_boxes = df_2d_boxes[df_2d_boxes['object_type'].isin(target_object_types)]

    if df_2d_boxes.empty:
        return pd.DataFrame()

    if 'x' in df_2d_boxes.columns and 'center_x' not in df_2d_boxes.columns:
        df_2d_boxes = df_2d_boxes.rename(columns={
            'x': 'center_x', 'y': 'center_y', 'width': 'box_width', 'length': 'box_height'
        })

    # --- STEP B: Inline Native Time-Sync ---
    def get_image_timestamp(row):
        try:
            ts_idx = sync_table['timestamp_nanoseconds'].index(row['timestamp'])
            return int(sync_table[row['camera']][ts_idx][0])
        except (ValueError, IndexError, KeyError):
            return None

    df_2d_boxes['image_associated_timestamp'] = df_2d_boxes.apply(get_image_timestamp, axis=1)
    df_2d_boxes = df_2d_boxes.dropna(subset=['image_associated_timestamp'])
    
    if df_2d_boxes.empty:
        return pd.DataFrame()
        
    df_2d_boxes['image_associated_timestamp'] = df_2d_boxes['image_associated_timestamp'].astype(int)

    # --- STEP C: SAM Execution & Color Extraction ---
    all_associations = []
    unique_images = df_2d_boxes[['camera', 'timestamp', 'image_associated_timestamp']].drop_duplicates()
    
    np_amber_lower = np.array(amber_lower_hsv, dtype=np.uint8)
    np_amber_upper = np.array(amber_upper_hsv, dtype=np.uint8)
    
    for index, row in tqdm(unique_images.iterrows(), total=len(unique_images), desc="Processing Images"):
        cam = row['camera']
        master_ts = row['timestamp']
        img_time = row['image_associated_timestamp'] 
        
        image_path = os.path.join(data_root, cam, f"{img_time}.jpg") 
        if not os.path.exists(image_path): 
            continue 

        raw_img = cv2.imread(image_path)
        if raw_img is None: continue
        img_rgb = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
        
        undistort_function = calib_data['cameras'][cam]['undistort_function']
        flat_img = undistort_function(img_rgb)
        pil_image = Image.fromarray(flat_img)

        img_hsv = cv2.cvtColor(flat_img, cv2.COLOR_RGB2HSV)
        full_amber_mask = cv2.inRange(img_hsv, np_amber_lower, np_amber_upper) > 0

        masks, scores = generate_sam3_masks(
            image_path=pil_image, 
            text_prompt=prompt, 
            exclude_prompt=exclude_prompt,   
            processor=processor, 
            model=model, 
            device=device, 
            conf_threshold=sam_conf_threshold, 
            mask_threshold=sam_mask_threshold
        )

        df_cars_in_image = df_2d_boxes[(df_2d_boxes['camera'] == cam) & (df_2d_boxes['timestamp'] == master_ts)]

        if len(masks) > 0:
            mask_amber_stats = []
            mask_color_stats = []
            
            for m in masks:
                mask_bool = m > 0
                total_px = np.sum(mask_bool)
                
                if total_px == 0:
                    mask_amber_stats.append((0, 0))
                    mask_color_stats.append((0, 0, 0))
                    continue
                    
                avg_hsv = tuple(np.mean(img_hsv[mask_bool], axis=0).round().astype(int))
                mask_color_stats.append(avg_hsv)
                
                amber_count = np.sum(mask_bool & full_amber_mask)
                mask_amber_stats.append((int(total_px), int(amber_count)))

            df_verified = associate_masks_to_boxes(
                df_2d_boxes=df_cars_in_image, 
                masks=masks, 
                scores=scores,
                amber_stats=mask_amber_stats, 
                color_stats=mask_color_stats, 
                containment_threshold=containment_threshold, 
                min_mask_area=min_mask_area,
                save_masks=save_masks  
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