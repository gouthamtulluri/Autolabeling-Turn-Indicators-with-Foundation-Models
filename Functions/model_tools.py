import os
import json
import pandas as pd
import numpy as np
from tqdm import tqdm
import cv2
import matplotlib.pyplot as plt
import torch
import torchvision # Added for custom NMS (IOU filtering)
from PIL import Image
from transformers import Sam3Processor, Sam3Model
import matplotlib.patches as patches

# ==========================================
# 1. SAM 3.1 MASK GENERATION
# ==========================================
def generate_sam3_masks(image, text_prompt, processor, model, device, conf_threshold=0.15, mask_threshold=0.5):
    """Generates masks with tunable confidence and boundary strictness."""
    orig_w, orig_h = image.size

    inputs = processor(images=image, text=text_prompt, return_tensors="pt").to(device)
    inputs = {k: v.to(torch.float16) if v.dtype == torch.float32 else v for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)

    results = processor.post_process_instance_segmentation(
        outputs, 
        threshold=conf_threshold, 
        mask_threshold=mask_threshold,
        target_sizes=[(orig_h, orig_w)]
    )[0]

    return results["masks"].cpu().numpy(), results["scores"].cpu().numpy()

# ==========================================
# 2. MATH & ASSOCIATION
# ==========================================
def associate_masks_to_boxes(df_2d_boxes, masks, scores, containment_threshold=0.50, min_mask_area=20):
    """Associates masks to boxes with tunable containment and area filters."""
    association_results = []

    for index, row in df_2d_boxes.iterrows():
        cx, cy, w, h = row['center_x'], row['center_y'], row['box_width'], row['box_height']
        xmin, ymin = int(cx - (w / 2)), int(cy - (h / 2))
        xmax, ymax = int(cx + (w / 2)), int(cy + (h / 2))

        best_probability = 0.0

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
                if prob > best_probability:
                    best_probability = prob

        if best_probability > 0:
            association_results.append({
                'camera': row['camera'],
                'track_id': int(row['track_id']),
                'timestamp': int(row['timestamp']),
                'object_type': row['object_type'],
                'sam_confidence': round(best_probability, 4)
            })

    return pd.DataFrame(association_results)
# ==========================================
# 3. THE PIPELINE ENGINE (UPDATED)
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
    sam_conf_threshold=0.15,      
    sam_mask_threshold=0.50,      
    containment_threshold=0.50,   
    min_mask_area=20              
):
    print("="*60)
    print(f"🚀 STARTING FULL 360° SAM 3.1 INFERENCE")
    print(f"🎯 Prompt: '{prompt}'")
    print("="*60)

    # --- STEP A: Process Dictionary into Master DataFrame ---
    if isinstance(camera_dataframes, dict):
        # Only collect dataframes that actually have bounding boxes
        valid_dfs = []
        for cam, df in camera_dataframes.items():
            if not df.empty:
                if 'camera' not in df.columns:
                    df['camera'] = cam
                valid_dfs.append(df)
        
        # If no cameras saw any cars, safely exit!
        if not valid_dfs:
            print("⚠️ No bounding boxes found in any camera. Exiting pipeline.")
            return pd.DataFrame()
            
        df_2d_boxes = pd.concat(valid_dfs, ignore_index=True)
    else:
        df_2d_boxes = camera_dataframes.copy()

    # Second safety net
    if df_2d_boxes.empty:
        print("⚠️ Master DataFrame is empty. Exiting pipeline.")
        return pd.DataFrame()

    if 'x' in df_2d_boxes.columns and 'center_x' not in df_2d_boxes.columns:
        df_2d_boxes = df_2d_boxes.rename(columns={'x': 'center_x', 'y': 'center_y', 'width': 'box_width', 'length': 'box_height'})

    # --- STEP B: Inline Native Time-Sync ---
    def get_image_timestamp(row):
        try:
            ts_idx = sync_table['timestamp_nanoseconds'].index(row['timestamp'])
            return int(sync_table[row['camera']][ts_idx][0])
        except (ValueError, IndexError, KeyError):
            return None

    # Explicitly create the column first to prevent the Pandas empty-apply bug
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

        # --- NEW UNDISTORTION LOGIC ---
        # 1. Load via OpenCV (matches native dataset pipeline)
        raw_img = cv2.imread(image_path)
        img_rgb = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
        
        # 2. Flatten the fisheye curvature
        undistort_function = calib_data['cameras'][cam]['undistort_function']
        flat_img = undistort_function(img_rgb)
        
        # 3. Convert flat numpy array back to PIL Image for SAM3
        pil_image = Image.fromarray(flat_img)
        # ------------------------------

        # Pass the pre-processed pil_image instead of the image_path
        masks, scores = generate_sam3_masks(
            image=pil_image,  # <--- CHANGED HERE
            text_prompt=prompt, processor=processor, 
            model=model, device=device, conf_threshold=sam_conf_threshold, 
            mask_threshold=sam_mask_threshold
        )

        df_cars_in_image = df_2d_boxes[(df_2d_boxes['camera'] == cam) & (df_2d_boxes['timestamp'] == master_ts)]

        if len(masks) > 0:
            df_verified = associate_masks_to_boxes(
                df_2d_boxes=df_cars_in_image, masks=masks, scores=scores,
                containment_threshold=containment_threshold, min_mask_area=min_mask_area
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