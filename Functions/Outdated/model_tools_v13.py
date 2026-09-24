import os
import math
import itertools
import ast
import numpy as np
import pandas as pd
import cv2
import torch
from PIL import Image
from tqdm import tqdm

# ==========================================
# 0. OPTIMIZED SAM 3.1 INFERENCE ENGINE (GPU TENSORS)
# ==========================================
def extract_mask_metrics(image_rgb, mask_array, amber_lower_hsv=(10, 60, 70), amber_upper_hsv=(30, 255, 255)):
    """
    Extracts the amber pixels mathematically, discarding perfectly black mask pixels.
    """
    valid_pixels_rgb = image_rgb[mask_array > 0]
    
    # Exclude any perfectly black pixels [0, 0, 0]
    non_black_mask = np.any(valid_pixels_rgb > 0, axis=1)
    valid_pixels_rgb = valid_pixels_rgb[non_black_mask]
    
    total_valid_pixels = len(valid_pixels_rgb)
    if total_valid_pixels == 0:
        return (0, 0), (0.0, 0.0, 0.0) 
        
    valid_pixels_rgb = valid_pixels_rgb.reshape(-1, 1, 3)
    valid_pixels_hsv = cv2.cvtColor(valid_pixels_rgb, cv2.COLOR_RGB2HSV).reshape(-1, 3)
    
    min_h, min_s, min_v = amber_lower_hsv
    max_h, max_s, max_v = amber_upper_hsv
    
    hues = valid_pixels_hsv[:, 0]
    sats = valid_pixels_hsv[:, 1]
    vals = valid_pixels_hsv[:, 2]
    
    amber_mask = (hues >= min_h) & (hues <= max_h) & (sats >= min_s) & (vals >= min_v)
    
    amber_pixels = valid_pixels_hsv[amber_mask]
    amber_pixel_count = len(amber_pixels)
    
    if amber_pixel_count > 0:
        avg_hsv = np.mean(amber_pixels, axis=0)
        average_orange_hsv = (round(float(avg_hsv[0]), 2), round(float(avg_hsv[1]), 2), round(float(avg_hsv[2]), 2))
    else:
        average_orange_hsv = (0.0, 0.0, 0.0)
    
    return (int(total_valid_pixels), int(amber_pixel_count)), average_orange_hsv

# ==========================================
# 1. OPTIMIZED SAM 3.1 INFERENCE ENGINE (GPU TENSORS)
# ==========================================
def generate_sam3_masks(image_path, text_prompt, processor, model, device, exclude_prompt=None, conf_threshold=0.15, mask_threshold=0.5):
    """Generates masks and returns them strictly as PyTorch GPU Tensors for downstream acceleration."""
    if isinstance(image_path, str):
        image = Image.open(image_path).convert("RGB")
    else:
        image = image_path.convert("RGB")

    orig_w, orig_h = image.size

    prompts = [text_prompt]
    if exclude_prompt is not None:
        prompts.append(exclude_prompt)

    inputs = processor(images=image, text=prompts, return_tensors="pt")
    inputs = {k: v.to(device=device, dtype=torch.float16 if v.dtype == torch.float32 else None) for k, v in inputs.items()}

    device_type = "cuda" if "cuda" in str(device) else "cpu"
    with torch.inference_mode(), torch.amp.autocast(device_type=device_type, dtype=torch.float16):
        outputs = model(**inputs)

    results = processor.post_process_instance_segmentation(
        outputs,
        threshold=conf_threshold,
        mask_threshold=mask_threshold,
        target_sizes=[(orig_h, orig_w)] * len(prompts)
    )

    # 🚨 HYBRID UPDATE: Keep masks and scores on the GPU
    target_masks = results[0]["masks"]
    target_scores = results[0]["scores"]

    if len(target_masks) == 0:
        return target_masks, target_scores

    if exclude_prompt is not None and len(results) > 1:
        exclude_masks = results[1]["masks"]
        if len(exclude_masks) > 0:
            forbidden_zone = torch.any(exclude_masks, dim=0)
            target_masks = target_masks & ~forbidden_zone
            valid_mask = target_masks.sum(dim=(1, 2)) > 10
            target_masks = target_masks[valid_mask]
            target_scores = target_scores[valid_mask]

    # Return raw Tensors directly
    return target_masks, target_scores


# ==========================================
# 2. 3D GEOMETRIC ASSOCIATION ENGINE (TENSOR MATH)
# ==========================================


def associate_masks_to_boxes(
    df_2d_boxes, 
    masks_tensor,        # 🚨 Input is now a GPU Tensor [N, H, W]
    scores_tensor,       # 🚨 Input is now a GPU Tensor [N]
    is_rear_flags,      
    amber_stats,    
    color_stats,    
    centroids_3d,
    containment_threshold=0.50, 
    min_mask_area=20, 
    num_generated=0,
    num_valid=0
):
    side_cameras = ['left_camera', 'right_camera']
    
    # 0. Set up image dimensions and device
    if len(masks_tensor) > 0:
        device = masks_tensor.device
        img_h, img_w = masks_tensor.shape[1], masks_tensor.shape[2]
    else:
        device = "cpu"
        img_h, img_w = 1080, 1920
        
    track_wins = {row['track_id']: [] for _, row in df_2d_boxes.iterrows()}

    # 1. Precompute Car Face Masks and Push to GPU
    cars = []
    for _, row in df_2d_boxes.iterrows():
        cam_name = row['camera']
        track_id = int(row['track_id'])
        yaw_val = row.get('yaw_3d', None)
        
        if cam_name in side_cameras:
            true_depth = abs(row['x_3d']) if 'x_3d' in row and not pd.isna(row['x_3d']) else float('inf')
        else:
            true_depth = abs(row['y_3d']) if 'y_3d' in row and not pd.isna(row['y_3d']) else float('inf')
            
        w, h = row.get('box_width', 0), row.get('box_height', 0)
        box_area = w * h
        car = {
            'track_id': track_id,
            'row': row,
            'true_depth': true_depth,
            'cam_name': cam_name,
            'yaw_3d': yaw_val,
            'box_area': box_area
        }
        
        # Prepare CPU masks
        cx, cy = row['center_x'], row['center_y']
        w, h = row.get('box_width', 0), row.get('box_height', 0)
        xmin, ymin = int(cx - (w / 2)), int(cy - (h / 2))
        xmax, ymax = int(cx + (w / 2)), int(cy + (h / 2))
        
        for f_type in ['front', 'rear']:
            c_str = row.get(f"{f_type}_corners_2d", None)
            valid = False
            mask_np = np.zeros((img_h, img_w), dtype=np.uint8)
            
            if type(c_str) != float and c_str is not None:
                try:
                    import ast
                    pts = np.array(ast.literal_eval(c_str)) if isinstance(c_str, str) else np.array(c_str)
                    if len(pts) > 0:
                        hull = cv2.convexHull(pts.astype(np.int32))
                        cv2.fillPoly(mask_np, [hull], 1)
                        valid = True
                except:
                    pass
            
            if not valid:
                cv2.rectangle(mask_np, (max(0, xmin), max(0, ymin)), (min(img_w, xmax), min(img_h, ymax)), 1, -1)
                
            import torch
            car[f"{f_type}_mask_tensor"] = torch.from_numpy(mask_np).to(device=device, dtype=torch.bool)
            
        cars.append(car)

    # 2. Assign Masks to Candidate Boxes (GPU Accelerated Overlaps)
    for i in range(len(masks_tensor)):
        mask = masks_tensor[i]                  # Shape: [H, W] on GPU
        score = scores_tensor[i].item()         # Pull score to CPU
        is_rear = is_rear_flags[i]
        a_stats = amber_stats[i]
        c_stats = color_stats[i]
        
        total_mask_pixels = a_stats[0]
        if total_mask_pixels < min_mask_area:
            continue
            
        # Fast GPU Centroid extraction
        y_coords, x_coords = torch.where(mask > 0)
        if len(x_coords) == 0: continue
        mask_cx = x_coords.float().mean().item()
        mask_cy = y_coords.float().mean().item()
            
        m3d = centroids_3d[i]
        candidates_2d = []
        candidates_3d = []
        box_padding = 0.2
        
        for car in cars:
            face_mask = car['rear_mask_tensor'] if is_rear else car['front_mask_tensor']
            pixels_in_box = torch.sum((mask > 0) & face_mask).item()
            
            if pixels_in_box > 0:
                candidates_2d.append({'car': car, 'containment': 0, 'pixels_in_box': pixels_in_box})
                # containment_ratio = pixels_in_box / total_mask_pixels
                # box_area = car.get('box_area', 0)
                # area_ratio = total_mask_pixels / box_area if box_area > 0 else 0
                # yaw = car['yaw_3d'] if car['yaw_3d'] is not None and not pd.isna(car['yaw_3d']) else 0.0
                # if car['cam_name'] in ['left_camera', 'right_camera']:
                #     import math
                #     perp_factor = abs(math.sin(yaw))
                # else:
                #     import math
                #     perp_factor = abs(math.cos(yaw))
                
                # dynamic_min_ratio = 0.002 * (1 - perp_factor) + 0.001 * perp_factor
                # dynamic_max_ratio = 0.30 * (1 - perp_factor) + 0.05 * perp_factor
                
                # if containment_ratio >= containment_threshold and dynamic_min_ratio <= area_ratio <= dynamic_max_ratio:
                #     candidates_2d.append({'car': car, 'containment': containment_ratio, 'pixels_in_box': pixels_in_box})
                    
            if m3d is not None:
                row = car['row']
                V_x, V_y = row['x_3d'], row['y_3d']
                yaw_val = row['yaw_3d'] if not pd.isna(row['yaw_3d']) else 0.0
                W = row.get('width_3d', 2.0)
                L = row.get('length_3d', 5.0)
                dx = m3d[0] - V_x
                dy = m3d[1] - V_y
                l_x = np.cos(yaw_val)*dx + np.sin(yaw_val)*dy
                l_y = -np.sin(yaw_val)*dx + np.cos(yaw_val)*dy
                if abs(l_x) <= (W/2 + box_padding) and abs(l_y) <= (L/2 + box_padding):
                    candidates_3d.append({'car': car, 'l_x': l_x, 'l_y': l_y})
                    
        # FUSED RESOLUTION LOGIC
        ids_2d = [c['car']['track_id'] for c in candidates_2d]
        ids_3d = [c['car']['track_id'] for c in candidates_3d]
        unique_track_ids = set(ids_2d + ids_3d)
        num_candidates = len(unique_track_ids)
        
        winner_car = None
        state_tag = 2
        is_left_vehicle = False
        
        if num_candidates == 1:
            track_id = list(unique_track_ids)[0]
            if track_id in ids_3d:
                state_tag = 1
                c3d = next(c for c in candidates_3d if c['car']['track_id'] == track_id)
                winner_car = c3d['car']
                is_left_vehicle = c3d['l_y'] > 0
            else:
                state_tag = 0
                c2d = next(c for c in candidates_2d if c['car']['track_id'] == track_id)
                winner_car = c2d['car']
                # 2D assignment
                row = winner_car['row']
                c_str = row.get("rear_corners_2d" if is_rear else "front_corners_2d", None)
                valid_corners = False
                vehicle_left_cx, vehicle_right_cx = None, None
                if type(c_str) != float and c_str is not None:
                    try:
                        pts = np.array(ast.literal_eval(c_str)) if isinstance(c_str, str) else np.array(c_str)
                        if len(pts) == 4:
                            if is_rear:
                                vehicle_right_cx, vehicle_left_cx = (pts[0][0] + pts[2][0])/2, (pts[1][0] + pts[3][0])/2
                            else:
                                vehicle_left_cx, vehicle_right_cx = (pts[0][0] + pts[2][0])/2, (pts[1][0] + pts[3][0])/2
                            valid_corners = True
                    except: pass
                if valid_corners:
                    is_left_vehicle = abs(mask_cx - vehicle_left_cx) < abs(mask_cx - vehicle_right_cx)
                else:
                    face_cx = row.get('rear_cx' if is_rear else 'front_cx', row['center_x'])
                    is_on_left_screen = mask_cx < face_cx
                    is_left_vehicle = (is_on_left_screen and is_rear) or (not is_on_left_screen and not is_rear)
                    
        elif num_candidates > 1:
            if len(candidates_3d) > 0:
                candidates_3d.sort(key=lambda x: x['car']['true_depth'])
                winner = candidates_3d[0]
                winner_car = winner['car']
                state_tag = 1
                is_left_vehicle = winner['l_y'] > 0

        if winner_car is not None:
            track_wins[winner_car['track_id']].append({
                'score': score, 
                'mask_cx': mask_cx, 'mask_cy': mask_cy,
                'area': a_stats[0], 'a_stats': a_stats, 'c_stats': c_stats,
                'is_rear': is_rear, 'yaw_3d': winner_car['yaw_3d'],
                'cam_name': winner_car['cam_name'],
                'state_tag': state_tag,
                'is_left_vehicle': is_left_vehicle
            })

    # C. Geometric Left/Right Assignment (New Flip Logic)
    updated_rows = []
    for _, row in df_2d_boxes.iterrows():
        row_dict = row.to_dict()
        track_id = int(row['track_id'])
        claimed_masks = track_wins[track_id]
        
        row_dict['frame_generated_masks'] = num_generated
        row_dict['frame_valid_masks'] = num_valid
        
        row_dict['left_pixel_count'] = None      
        row_dict['left_avg_hsv_opc'] = None 
        row_dict['left_mask_cx'] = None          
        row_dict['left_mask_cy'] = None          
        row_dict['left_is_rear'] = None          
        
        row_dict['right_pixel_count'] = None
        row_dict['right_avg_hsv_opc'] = None
        row_dict['right_mask_cx'] = None         
        row_dict['right_mask_cy'] = None         
        row_dict['right_is_rear'] = None         
        
        row_dict['associated_masks'] = "[]"
        
        if claimed_masks:
            # 1. Sort masks by SAM Score (Descending)
            claimed_masks = sorted(claimed_masks, key=lambda x: x['score'], reverse=True)
            
            for m in claimed_masks:
                is_rear_target = m['is_rear'] 
                
                c_str = row.get("rear_corners_2d" if is_rear_target else "front_corners_2d", None)
                valid_corners = False
                vehicle_left_cx, vehicle_right_cx = None, None
                
                if type(c_str) != float and c_str is not None:
                    try:
                        pts = np.array(ast.literal_eval(c_str)) if isinstance(c_str, str) else np.array(c_str)
                        if len(pts) == 4:
                            # 3D Order mapping from transform_v4.py:
                            # Rear  -> [RightBottom, LeftBottom, RightTop, LeftTop]
                            # Front -> [LeftBottom, RightBottom, LeftTop, RightTop]
                            if is_rear_target:
                                vehicle_right_cx = (pts[0][0] + pts[2][0]) / 2.0
                                vehicle_left_cx  = (pts[1][0] + pts[3][0]) / 2.0
                            else:
                                vehicle_left_cx  = (pts[0][0] + pts[2][0]) / 2.0
                                vehicle_right_cx = (pts[1][0] + pts[3][0]) / 2.0
                            valid_corners = True
                    except:
                        pass
                
                if valid_corners:
                    dist_to_vehicle_left = abs(m['mask_cx'] - vehicle_left_cx)
                    dist_to_vehicle_right = abs(m['mask_cx'] - vehicle_right_cx)
                    is_left_vehicle = dist_to_vehicle_left < dist_to_vehicle_right
                else:
                    # Fallback to centroid logic if corners are invalid
                    if is_rear_target and 'rear_cx' in row and not pd.isna(row['rear_cx']): face_cx = row['rear_cx']
                    elif not is_rear_target and 'front_cx' in row and not pd.isna(row['front_cx']): face_cx = row['front_cx']
                    else: face_cx = row['center_x']
                    
                    is_on_left = m['mask_cx'] < face_cx
                    is_left_vehicle = (is_on_left and is_rear_target) or (not is_on_left and not is_rear_target)
                
                if is_left_vehicle:
                    if row_dict['left_pixel_count'] is None:
                        row_dict['left_pixel_count'] = m['a_stats']
                        row_dict['left_avg_hsv_opc'] = m['c_stats']
                        row_dict['left_mask_cx'] = m['mask_cx']
                        row_dict['left_mask_cy'] = m['mask_cy']
                        row_dict['left_is_rear'] = is_rear_target
                else:
                    if row_dict['right_pixel_count'] is None:
                        row_dict['right_pixel_count'] = m['a_stats']
                        row_dict['right_avg_hsv_opc'] = m['c_stats']
                        row_dict['right_mask_cx'] = m['mask_cx']
                        row_dict['right_mask_cy'] = m['mask_cy']
                        row_dict['right_is_rear'] = is_rear_target

            # Audit Log explicitly captures the true Y-coordinate
            row_dict['associated_masks'] = str([
                [m['mask_cx'], m['mask_cy'], round(m['score'], 4), m['a_stats'], m['c_stats']] for m in claimed_masks
            ])

        updated_rows.append(row_dict)

    return pd.DataFrame(updated_rows)

# ==========================================
# 3. MASTER PIPELINE ENGINE (Atomic + Hybrid)
# ==========================================
def process_all_valid_images_with_sam(
    camera_dataframes, 
    sync_table,     
    calib_data,
    data_root, 
    processor, 
    model, 
    device, 
    inference_targets=None,
    exclude_prompt=None,          
    sam_conf_threshold=0.50,      
    sam_mask_threshold=0.80,      
    containment_threshold=0.50,   
    min_mask_area=20,
    amber_lower_hsv=(10, 60, 70),  
    amber_upper_hsv=(30, 255, 255),  
    target_object_types=['Car', 'Van', 'Truck', 'Bus', 'Trailer', 'E-Scooter', 'Motorcycle'],
    save_csv=False,
    depth_processor=None,
    depth_model=None
):
    """CSV Parameters"""
    output_dir="runs/result"
    checkpoint_interval=200
    
    """Orchestrates the Tensor Relay Race: GPU AI generation -> CPU OpenCV extraction -> GPU Geometric Intersection."""
    
    # Safely default to our robust atomic targets if none are provided
    if inference_targets is None:
        inference_targets = [
            {"text": "car taillight", "is_rear": True},
            {"text": "car headlight", "is_rear": False}
        ]

    print("="*60)
    print(f"🚀 STARTING FULL 360° HYBRID-TENSOR INFERENCE")
    print(f"📦 Target Objects: {target_object_types}") 
    print(f"🎯 Atomic Targets: {[t['text'] for t in inference_targets]}") 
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
        if not valid_dfs: return pd.DataFrame()
        df_2d_boxes = pd.concat(valid_dfs, ignore_index=True)
    else:
        df_2d_boxes = camera_dataframes.copy()
        if not df_2d_boxes.empty and 'object_type' in df_2d_boxes.columns:
            df_2d_boxes = df_2d_boxes[df_2d_boxes['object_type'].isin(target_object_types)]

    if df_2d_boxes.empty: return pd.DataFrame()

    if 'x' in df_2d_boxes.columns and 'center_x' not in df_2d_boxes.columns:
        df_2d_boxes = df_2d_boxes.rename(columns={'x': 'center_x', 'y': 'center_y', 'width': 'box_width', 'length': 'box_height'})

    # B. Time-Syncing
    def get_image_timestamp(row):
        try:
            ts_idx = sync_table['timestamp_nanoseconds'].index(row['timestamp'])
            return int(sync_table[row['camera']][ts_idx][0])
        except (ValueError, IndexError, KeyError):
            return None

    df_2d_boxes['image_associated_timestamp'] = df_2d_boxes.apply(get_image_timestamp, axis=1)
    df_2d_boxes = df_2d_boxes.dropna(subset=['image_associated_timestamp'])
    
    if df_2d_boxes.empty: return pd.DataFrame()
    df_2d_boxes['image_associated_timestamp'] = df_2d_boxes['image_associated_timestamp'].astype(int)

    # C. Image Processing & Execution
    all_associations = []
    unique_images = df_2d_boxes[['camera', 'timestamp', 'image_associated_timestamp']].drop_duplicates()
    
    np_amber_lower = np.array(amber_lower_hsv, dtype=np.uint8)
    np_amber_upper = np.array(amber_upper_hsv, dtype=np.uint8)
    
    for index, row in tqdm(unique_images.iterrows(), total=len(unique_images), desc="Processing Images"):
        cam = row['camera']
        master_ts = row['timestamp']
        img_time = row['image_associated_timestamp'] 
        
        # 🚨 FIX 1: Extract the cars for this image immediately so they aren't forgotten
        df_cars_in_image = df_2d_boxes[(df_2d_boxes['camera'] == cam) & (df_2d_boxes['timestamp'] == master_ts)]
        if df_cars_in_image.empty: 
            continue

        image_path = os.path.join(data_root, cam, f"{img_time}.jpg") 
        
        # 🚨 FIX 2: Preserve cars with blank stats if image is missing
        if not os.path.exists(image_path): 
            df_blank = associate_masks_to_boxes(df_cars_in_image, [], [], [], [], [], [])
            all_associations.append(df_blank)
            continue 
        
        raw_img = cv2.imread(image_path)
        
        # 🚨 FIX 3: Preserve cars with blank stats if image is corrupted
        if raw_img is None: 
            df_blank = associate_masks_to_boxes(df_cars_in_image, [], [], [], [], [], [])
            all_associations.append(df_blank)
            continue
            
        img_rgb = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
        
        undistort_function = calib_data['cameras'][cam]['undistort_function']
        flat_img = undistort_function(img_rgb)
        pil_image = Image.fromarray(flat_img)
        

        # --- NEW: FUSED 3D DENSE DEPTH PIPELINE ---
        from Functions.cnn_dense_depth import get_dense_metric_depth
        
        lidar_path = os.path.join(data_root, "middle_lidar", f"{master_ts}.npz")
        valid_lidar = os.path.exists(lidar_path)
        
        K = None
        lTc = None
        dense_cam_z = None

        if valid_lidar is None:
            print("valid_lidar is None")
        
        if valid_lidar and depth_model is not None:
            lidar_data = np.load(lidar_path)
            pts_raw = np.vstack([lidar_data['x'], lidar_data['y'], lidar_data['z']]).T
            pts_hom = np.hstack((pts_raw, np.ones((pts_raw.shape[0], 1))))
            
            vTl = np.array(calib_data['lidars']['middle_lidar']['vTl'], dtype=np.float64)
            cam_calib = calib_data['cameras'][cam]
            cTv = np.array(cam_calib['cTv'], dtype=np.float64)
            K = np.array(cam_calib['K_undistortion'], dtype=np.float64)
            
            cTl = cTv @ vTl
            lTc = np.linalg.inv(cTl)
            cam_points = (cTl @ pts_hom.T).T
            
            valid_z = cam_points[:, 2] > 0
            cam_points = cam_points[valid_z]
            
            img_pts = (K @ cam_points[:, :3].T).T
            img_pts[:, 0] /= img_pts[:, 2]
            img_pts[:, 1] /= img_pts[:, 2]
            
            u = np.round(img_pts[:, 0]).astype(int)
            v = np.round(img_pts[:, 1]).astype(int)
            cam_z = cam_points[:, 2]
            
            img_h, img_w = flat_img.shape[:2]
            valid_uv = (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)
            u_valid, v_valid, cam_z_valid = u[valid_uv], v[valid_uv], cam_z[valid_uv]
            
            dense_cam_z = get_dense_metric_depth(flat_img, u_valid, v_valid, cam_z_valid, depth_processor, depth_model, device)
        # ----------------------------------------
        
        # Phase 1: Atomic AI Inference (GPU Tensors)
        all_masks_tensors = []
        all_scores_tensors = []
        all_is_rear_flags = []
        
        for target in inference_targets:
            masks_t, scores_t = generate_sam3_masks(
                image_path=pil_image, 
                text_prompt=target["text"], 
                exclude_prompt=exclude_prompt,   
                processor=processor, model=model, device=device, 
                conf_threshold=sam_conf_threshold, mask_threshold=sam_mask_threshold
            )
            
            if len(masks_t) > 0:
                all_masks_tensors.append(masks_t)
                all_scores_tensors.append(scores_t)
                all_is_rear_flags.extend([target["is_rear"]] * len(masks_t))

        # (Note: df_cars_in_image used to be extracted here. It is now safely at the top).

        # 🚨 FIX 4: Preserve cars with blank stats if SAM finds zero masks
        if len(all_masks_tensors) == 0:
            df_blank = associate_masks_to_boxes(df_cars_in_image, [], [], [], [], [], [])
            all_associations.append(df_blank)
            continue
            
        # Concat GPU Tensors
        master_masks_tensor = torch.cat(all_masks_tensors, dim=0)
        master_scores_tensor = torch.cat(all_scores_tensors, dim=0)

        # Phase 2: OpenCV Amber Math
        mask_amber_stats = []
        mask_color_stats = []
        num_valid_masks = 0
        
        masks_cpu = master_masks_tensor.cpu().numpy()
        
        mask_centroids_3d = []
        for m_np in masks_cpu:
            stats, hsv_avg = extract_mask_metrics(
                image_rgb=flat_img, mask_array=m_np, 
                amber_lower_hsv=amber_lower_hsv, amber_upper_hsv=amber_upper_hsv
            )
            
            total_px = stats[0]
            if total_px < min_mask_area:
                mask_amber_stats.append((int(total_px), 0))
                mask_color_stats.append((0, 0, 0))
                mask_centroids_3d.append(None)
                continue
                
            num_valid_masks += 1
            mask_amber_stats.append(stats)
            mask_color_stats.append(hsv_avg)
            
            median_3d = None
            if dense_cam_z is None:
                print("dense_cam_z is None")
            if K is None:
                print("K is None")
            if lTc is None:
                print("lTc is None")
            
            if dense_cam_z is not None and K is not None and lTc is not None:
                y_indices, x_indices = np.where(m_np > 0)
                if len(x_indices) > 0:
                    cx_pixel = int(np.mean(x_indices))
                    cy_pixel = int(np.mean(y_indices))
                    mask_depths = dense_cam_z[m_np > 0]
                    if len(mask_depths) > 0:
                        median_cam_z = np.median(mask_depths)
                        X_c = (cx_pixel - K[0,2]) * median_cam_z / K[0,0]
                        Y_c = (cy_pixel - K[1,2]) * median_cam_z / K[1,1]
                        cam_point_3d = np.array([X_c, Y_c, median_cam_z, 1.0])
                        median_3d = (lTc @ cam_point_3d)[:3]
            mask_centroids_3d.append(median_3d)

        # Phase 3: Hardware Hybrid Geometric Engine 
        df_verified = associate_masks_to_boxes(
            df_2d_boxes=df_cars_in_image, 
            masks_tensor=master_masks_tensor, 
            scores_tensor=master_scores_tensor,
            is_rear_flags=all_is_rear_flags,  
            amber_stats=mask_amber_stats, 
            color_stats=mask_color_stats, 
            centroids_3d=mask_centroids_3d, 
            containment_threshold=containment_threshold, 
            min_mask_area=min_mask_area,
            num_generated=len(master_masks_tensor),    
            num_valid=num_valid_masks    
        )
        
        if not df_verified.empty:
            all_associations.append(df_verified)
            
        if save_csv and len(all_associations) > 0 and len(all_associations) % checkpoint_interval == 0:
            os.makedirs(output_dir, exist_ok=True)
            chkpt_df = pd.concat([d.dropna(axis=1, how='all') for d in all_associations], ignore_index=True)
            chkpt_path = os.path.join(output_dir, "SAM3_hybrid_checkpoint.csv")
            chkpt_df.to_csv(chkpt_path, index=False)
            tqdm.write(f"  💾 CHECKPOINT: Flushed {len(chkpt_df)} rows to {chkpt_path}")

    # D. Final Master DataFrame Stitching
    if all_associations:
        # 🚨 THE FIX: Strip entirely empty columns from the individual chunks to silence the FutureWarning
        cleaned_associations = [df.dropna(axis=1, how='all') for df in all_associations]
        
        # Stitch them together (Pandas will automatically rebuild any missing columns with clean NaNs)
        df_final_master = pd.concat(cleaned_associations, ignore_index=True)
        
        df_final_master = df_final_master.sort_values(by=['timestamp', 'camera', 'track_id']).reset_index(drop=True)
        
        if 'image_associated_timestamp' in df_final_master.columns:
            df_final_master = df_final_master.drop(columns=['image_associated_timestamp'])
        
        if save_csv:
            os.makedirs(output_dir, exist_ok=True)
            final_path = os.path.join(output_dir, "SAM3_hybrid_final.csv")
            df_final_master.to_csv(final_path, index=False)
            print(f"💾 FINAL SAVED: {final_path}")
            
        print("\n🎉 PIPELINE COMPLETE!")
        return df_final_master
    else:
        print("\n⚠️ PIPELINE COMPLETE: No matches found.")
        return pd.DataFrame()
