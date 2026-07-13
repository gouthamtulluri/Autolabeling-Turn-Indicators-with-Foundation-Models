import os
import math
import itertools
import numpy as np
import pandas as pd
import cv2
import torch
from PIL import Image
from tqdm import tqdm

# ==========================================
# 1. OPTIMIZED SAM 3.1 INFERENCE ENGINE
# ==========================================
def generate_sam3_masks(image_path, text_prompt, processor, model, device, exclude_prompt=None, conf_threshold=0.15, mask_threshold=0.5):
    """Generates masks with tunable confidence and negative prompting, optimized for batched GPU execution."""
    if isinstance(image_path, str):
        image = Image.open(image_path).convert("RGB")
    else:
        image = image_path.convert("RGB")

    orig_w, orig_h = image.size

    # 1. Batch the prompts to run the Vision Encoder ONLY ONCE
    prompts = [text_prompt]
    if exclude_prompt is not None:
        prompts.append(exclude_prompt)

    # Prepare inputs
    inputs = processor(images=image, text=prompts, return_tensors="pt")
    
    # Single-pass dictionary cast to device and float16
    inputs = {k: v.to(device=device, dtype=torch.float16 if v.dtype == torch.float32 else None) for k, v in inputs.items()}

    # 2. Use inference_mode instead of no_grad
    device_type = "cuda" if "cuda" in str(device) else "cpu"
    with torch.inference_mode(), torch.amp.autocast(device_type=device_type, dtype=torch.float16):
        outputs = model(**inputs)

    # Post-process (returns a list of dictionaries, one for each prompt in the batch)
    results = processor.post_process_instance_segmentation(
        outputs,
        threshold=conf_threshold,
        mask_threshold=mask_threshold,
        target_sizes=[(orig_h, orig_w)] * len(prompts)
    )

    # Extract target masks directly as GPU Tensors
    target_masks = results[0]["masks"]
    target_scores = results[0]["scores"]

    if len(target_masks) == 0:
        return target_masks.cpu().numpy(), target_scores.cpu().numpy()

    # 3. Perform Exclusion Math entirely on the GPU
    if exclude_prompt is not None and len(results) > 1:
        exclude_masks = results[1]["masks"]
        
        if len(exclude_masks) > 0:
            forbidden_zone = torch.any(exclude_masks, dim=0)
            target_masks = target_masks & ~forbidden_zone
            
            valid_mask = target_masks.sum(dim=(1, 2)) > 10
            target_masks = target_masks[valid_mask]
            target_scores = target_scores[valid_mask]

    # 4. Move finalized, minimal payload to CPU
    return target_masks.cpu().numpy(), target_scores.cpu().numpy()


# ==========================================
# 2. 3D GEOMETRIC ASSOCIATION ENGINE
# ==========================================
def associate_masks_to_boxes(
    df_2d_boxes, 
    masks, 
    scores, 
    amber_stats=None,    
    color_stats=None,    
    containment_threshold=0.50, 
    min_mask_area=20, 
    mask_save_dir="runs/sam3_masks", 
    save_masks=False,
    is_rear=True,        
    num_generated=0,     
    num_valid=0          
):
    """Resolves occlusions using 3D depth and maps masks using a Dynamic Symmetry Cost Function."""
    if save_masks:
        os.makedirs(mask_save_dir, exist_ok=True)
    
    yaw_col = 'yaw_3d'            
    min_ratio_parallel, max_ratio_parallel = 0.002, 0.30
    min_ratio_perp, max_ratio_perp = 0.001, 0.05
    side_cameras = ['left_camera', 'right_camera']

    if amber_stats is None: amber_stats = [(0, 0)] * len(masks)
    if color_stats is None: color_stats = [(0, 0, 0)] * len(masks)

    track_wins = {row['track_id']: [] for _, row in df_2d_boxes.iterrows()}

    # A. Match masks to candidate boxes safely
    for mask, score, a_stats, c_stats in zip(masks, scores, amber_stats, color_stats):
        total_mask_pixels = np.sum(mask > 0)
        if total_mask_pixels < min_mask_area:
            continue
            
        candidate_boxes = []
        for index, row in df_2d_boxes.iterrows():
            cx, cy, w, h = row['center_x'], row['center_y'], row['box_width'], row['box_height']
            xmin, ymin = int(cx - (w / 2)), int(cy - (h / 2))
            xmax, ymax = int(cx + (w / 2)), int(cy + (h / 2))
            cam, track_id = row['camera'], int(row['track_id'])

            y1, y2 = max(0, ymin), min(mask.shape[0], ymax)
            x1, x2 = max(0, xmin), min(mask.shape[1], xmax)

            mask_inside_box = mask[y1:y2, x1:x2]
            pixels_in_box = np.sum(mask_inside_box > 0)
            if pixels_in_box == 0: continue

            containment_ratio = pixels_in_box / total_mask_pixels
            box_area = w * h
            area_ratio = total_mask_pixels / box_area if box_area > 0 else 0

            # Dynamic Depth & Yaw Routing
            if cam in side_cameras:
                true_depth = abs(row['x_3d']) if 'x_3d' in row and not pd.isna(row['x_3d']) else float('inf')
                perp_factor = abs(math.sin(row.get(yaw_col, 0.0)))
            else:
                true_depth = abs(row['y_3d']) if 'y_3d' in row and not pd.isna(row['y_3d']) else float('inf')
                perp_factor = abs(math.cos(row.get(yaw_col, 0.0)))
                
            dynamic_min_ratio = min_ratio_parallel * (1 - perp_factor) + min_ratio_perp * perp_factor
            dynamic_max_ratio = max_ratio_parallel * (1 - perp_factor) + max_ratio_perp * perp_factor

            if containment_ratio >= containment_threshold and dynamic_min_ratio <= area_ratio <= dynamic_max_ratio:
                candidate_boxes.append({'row': row, 'containment': containment_ratio, 'true_depth': true_depth})

        # B. Resolve Occlusion Tie-Breakers
        if candidate_boxes:
            candidate_boxes.sort(key=lambda x: (-x['containment'], x['true_depth']))
            winning_candidate = candidate_boxes[0]
            best_box_row = winning_candidate['row']
            
            y_coords, x_coords = np.nonzero(mask)
            mask_cx = np.mean(x_coords) if len(x_coords) > 0 else 0
            mask_cy = np.mean(y_coords) if len(y_coords) > 0 else 0
            
            track_wins[int(best_box_row['track_id'])].append({
                'mask': mask, 
                'score': float(score), 
                'mask_cx': mask_cx, 
                'mask_cy': mask_cy,
                'area': len(x_coords),
                'a_stats': a_stats, 
                'c_stats': c_stats,
                'perp_factor': perp_factor
            })

    # C. Geometric Left/Right Assignment (Using Symmetry Cost Function)
    updated_rows = []
    for _, row in df_2d_boxes.iterrows():
        row_dict = row.to_dict()
        track_id = int(row['track_id'])
        claimed_masks = track_wins[track_id]
        
        row_dict['frame_generated_masks'] = num_generated
        row_dict['frame_valid_masks'] = num_valid
        row_dict['left_pixel_count'] = None      
        row_dict['left_avg_hsv_opc'] = None      
        row_dict['right_pixel_count'] = None
        row_dict['right_avg_hsv_opc'] = None
        row_dict['associated_masks'] = "[]"
        
        if claimed_masks:
            vehicle_cx = row['center_x']
            box_h = row['box_height']
            box_w = row['box_width']
            
            if len(claimed_masks) == 1:
                m = claimed_masks[0]
                is_on_left = m['mask_cx'] < vehicle_cx
                
                if (is_on_left and is_rear) or (not is_on_left and not is_rear):
                    row_dict['left_pixel_count'] = m['a_stats']
                    row_dict['left_avg_hsv_opc'] = m['c_stats']
                else:
                    row_dict['right_pixel_count'] = m['a_stats']
                    row_dict['right_avg_hsv_opc'] = m['c_stats']
                    
            elif len(claimed_masks) >= 2:
                best_pair = None
                lowest_cost = float('inf')
                
                vehicle_perp_factor = claimed_masks[0]['perp_factor']
                parallel_factor = 1.0 - vehicle_perp_factor
                
                # Compare every possible pair of masks to find the true headlights
                for m1, m2 in itertools.combinations(claimed_masks, 2):
                    dy_raw = abs(m1['mask_cy'] - m2['mask_cy']) / box_h
                    dy_penalty = dy_raw * (2.0 * parallel_factor)
                    
                    pair_midpoint_x = (m1['mask_cx'] + m2['mask_cx']) / 2.0
                    dx_sym_raw = abs(pair_midpoint_x - vehicle_cx) / box_w
                    dx_sym_penalty = dx_sym_raw * (2.0 * parallel_factor)
                    
                    size_ratio = min(m1['area'], m2['area']) / max(m1['area'], m2['area'])
                    size_penalty = 1.0 - size_ratio
                    
                    conf_bonus = (m1['score'] + m2['score']) / 2.0
                    
                    cost = dy_penalty + dx_sym_penalty + size_penalty - conf_bonus
                    
                    if cost < lowest_cost:
                        lowest_cost = cost
                        best_pair = (m1, m2)
                
                left_m, right_m = (best_pair[0], best_pair[1]) if best_pair[0]['mask_cx'] < best_pair[1]['mask_cx'] else (best_pair[1], best_pair[0])
                
                if is_rear:
                    row_dict['left_pixel_count'] = left_m['a_stats']
                    row_dict['left_avg_hsv_opc'] = left_m['c_stats']
                    row_dict['right_pixel_count'] = right_m['a_stats']
                    row_dict['right_avg_hsv_opc'] = right_m['c_stats']
                else:
                    row_dict['left_pixel_count'] = right_m['a_stats']
                    row_dict['left_avg_hsv_opc'] = right_m['c_stats']
                    row_dict['right_pixel_count'] = left_m['a_stats']
                    row_dict['right_avg_hsv_opc'] = left_m['c_stats']

            row_dict['associated_masks'] = str([
                [m['mask_cx'], m['mask_cy'], round(m['score'], 4), m['a_stats'], m['c_stats']] for m in claimed_masks
            ])

        updated_rows.append(row_dict)

    return pd.DataFrame(updated_rows)


# ==========================================
# 3. MASTER PIPELINE ENGINE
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
    """Processes sequential sensor data, generates SAM masks, extracts colors, and maps them to 3D targets."""
    print("="*60)
    print(f"🚀 STARTING FULL 360° SAM 3.1 INFERENCE")
    print(f"🎯 Target Prompt: '{prompt}'")
    print(f"📦 Target Objects: {target_object_types}") 
    if exclude_prompt:            
        print(f"🚫 Exclude Prompt: '{exclude_prompt}'")
    if not save_masks:
        print(f"⚡ I/O Bypass Active: Masks will not be saved to disk")
    print("="*60)

    # A. Dynamic Target Filtering
    if isinstance(camera_dataframes, dict):
        valid_dfs = []
        for cam, df in camera_dataframes.items():
            if not df.empty:
                df_filtered = df[df['object_type'].isin(target_object_types)].copy()
                if not df_filtered.empty:
                    if 'camera' not in df_filtered.columns:
                        df_filtered['camera'] = cam
                    valid_dfs.append(df_filtered)
        if not valid_dfs:
            return pd.DataFrame()
        df_2d_boxes = pd.concat(valid_dfs, ignore_index=True)
    else:
        df_2d_boxes = camera_dataframes.copy()
        if not df_2d_boxes.empty and 'object_type' in df_2d_boxes.columns:
            df_2d_boxes = df_2d_boxes[df_2d_boxes['object_type'].isin(target_object_types)]

    if df_2d_boxes.empty:
        return pd.DataFrame()

    if 'x' in df_2d_boxes.columns and 'center_x' not in df_2d_boxes.columns:
        df_2d_boxes = df_2d_boxes.rename(columns={
            'x': 'center_x', 'y': 'center_y', 'width': 'box_width', 'length': 'box_height'
        })

    # B. Time-Syncing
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

    # C. Image Processing & Execution
    all_associations = []
    unique_images = df_2d_boxes[['camera', 'timestamp', 'image_associated_timestamp']].drop_duplicates()
    
    np_amber_lower = np.array(amber_lower_hsv, dtype=np.uint8)
    np_amber_upper = np.array(amber_upper_hsv, dtype=np.uint8)
    
    is_rear_target = "taillight" in prompt.lower()
    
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
            image_path=pil_image, text_prompt=prompt, exclude_prompt=exclude_prompt,   
            processor=processor, model=model, device=device, 
            conf_threshold=sam_conf_threshold, mask_threshold=sam_mask_threshold
        )

        df_cars_in_image = df_2d_boxes[(df_2d_boxes['camera'] == cam) & (df_2d_boxes['timestamp'] == master_ts)]

        mask_amber_stats = []
        mask_color_stats = []
        num_valid_masks = 0
        
        if len(masks) > 0:
            for m in masks:
                mask_bool = m > 0
                total_px = np.sum(mask_bool)
                
                if total_px < min_mask_area:
                    mask_amber_stats.append((0, 0))
                    mask_color_stats.append((0, 0, 0))
                    continue
                    
                num_valid_masks += 1
                
                # 🚨 NEW: Create a boolean mask of ONLY the amber pixels inside the SAM mask
                amber_pixels_mask = mask_bool & full_amber_mask
                amber_count = np.sum(amber_pixels_mask)
                
                # 🚨 NEW: Calculate HSV ONLY for the amber pixels. Default to 0 if none exist.
                if amber_count > 0:
                    avg_hsv_amber_only = tuple(np.mean(img_hsv[amber_pixels_mask], axis=0).round().astype(int))
                else:
                    avg_hsv_amber_only = (0, 0, 0)
                
                mask_color_stats.append(avg_hsv_amber_only)
                mask_amber_stats.append((int(total_px), int(amber_count)))

        df_verified = associate_masks_to_boxes(
            df_2d_boxes=df_cars_in_image, 
            masks=masks, 
            scores=scores,
            amber_stats=mask_amber_stats, 
            color_stats=mask_color_stats, 
            containment_threshold=containment_threshold, 
            min_mask_area=min_mask_area,
            save_masks=save_masks,
            is_rear=is_rear_target,      
            num_generated=len(masks),    
            num_valid=num_valid_masks    
        )
        
        if not df_verified.empty:
            all_associations.append(df_verified)

    # D. Final Master DataFrame Stitching & Cleanup
    if all_associations:
        df_final_master = pd.concat(all_associations, ignore_index=True)
        df_final_master = df_final_master.sort_values(by=['timestamp', 'camera', 'track_id']).reset_index(drop=True)
        
        if 'image_associated_timestamp' in df_final_master.columns:
            df_final_master = df_final_master.drop(columns=['image_associated_timestamp'])
            
        print("\n🎉 PIPELINE COMPLETE!")
        return df_final_master
    else:
        print("\n⚠️ PIPELINE COMPLETE: No matches found.")
        return pd.DataFrame()