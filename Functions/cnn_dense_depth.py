import os
import math
import cv2
import ast
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
from IPython.display import display
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

def load_depth_model(model_name="Intel/dpt-large", device="cuda"):
    print(f"Loading Dense Depth CNN: {model_name} on {device}")
    processor = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModelForDepthEstimation.from_pretrained(model_name).to(device)
    model.eval()
    return processor, model

def get_dense_metric_depth(image_np, lidar_u, lidar_v, lidar_cam_z, processor, model, device):
    """
    Predicts relative dense depth using CNN, then scales it to metric depth using sparse LiDAR hits.
    Supports both HuggingFace pipelines (processor != None) and Depth Anything V3 (processor == None).
    """
    H_img, W_img = image_np.shape[:2]
    
    if processor is None:
        # 🚀 Depth Anything V3 Path (Custom Model)
        import os, sys
        from contextlib import redirect_stdout
        with torch.no_grad():
            # Suppress the noisy [INFO] prints from the model itself
            with open(os.devnull, 'w') as f, redirect_stdout(f):
                if hasattr(model, 'infer_image'):
                    raw_depth = model.infer_image(image_np) # DA v2/v3 standard API
                elif hasattr(model, 'inference'):
                    pred = model.inference([image_np]) # Fallback for some wrapper APIs
                    raw_depth = pred.depth[0] if hasattr(pred, 'depth') else pred[0]
                else:
                    # If it's a raw torch module without infer_image wrapper
                    from torchvision.transforms import Compose
                    raw_depth = model(torch.from_numpy(image_np).permute(2,0,1).unsqueeze(0).float().to(device))
                    raw_depth = raw_depth.squeeze().cpu().numpy()
                
        # Resize to original image shape if needed
        if raw_depth.shape[:2] != (H_img, W_img):
            disparity = cv2.resize(raw_depth, (W_img, H_img), interpolation=cv2.INTER_CUBIC)
        else:
            disparity = raw_depth
    else:
        # 🚀 HuggingFace Path
        pil_image = Image.fromarray(image_np) if not isinstance(image_np, Image.Image) else image_np
        inputs = processor(images=pil_image, return_tensors="pt").to(device)
        with torch.no_grad():
            outputs = model(**inputs)
            predicted_depth = outputs.predicted_depth
    
        prediction = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=(H_img, W_img),
            mode="bicubic",
            align_corners=False,
        )
        # DPT predicts DISPARITY (inverse depth). We must invert it.
        disparity = prediction.squeeze().cpu().numpy()
    
    H, W = disparity.shape
    valid_mask = (lidar_u >= 0) & (lidar_u < W) & (lidar_v >= 0) & (lidar_v < H) & (lidar_cam_z > 0)
    
    u = lidar_u[valid_mask]
    v = lidar_v[valid_mask]
    z = lidar_cam_z[valid_mask]
    
    if len(z) < 10:
        return np.ones((H, W)) * 10.0 # fallback
        
    disp_sampled = disparity[v, u]
    
    # Avoid zero disparity
    valid_disp = disp_sampled > 1e-6
    if not np.any(valid_disp):
        return np.ones((H, W)) * 10.0
        
    disp_sampled = disp_sampled[valid_disp]
    z = z[valid_disp]
    u = u[valid_disp]
    v = v[valid_disp]
    
    # Disparity is inversely proportional to depth: Z = Scale / disp
    # Calculate the exact local scale factor for every valid LiDAR point
    sparse_scales = z * disp_sampled
    global_median_scale = np.median(sparse_scales)
    
    # Create coordinate grids for interpolation
    from scipy.interpolate import griddata
    grid_x, grid_y = np.meshgrid(np.arange(W), np.arange(H))
    points = np.vstack((u, v)).T
    
    # Interpolate the sparse scale factors across the entire 2D image
    # method='linear' creates a smooth triangulation between LiDAR hits
    # areas outside the convex hull (e.g. sky) fall back to the global median scale
    dense_scale_map = griddata(
        points, sparse_scales, (grid_x, grid_y), 
        method='linear', fill_value=global_median_scale
    )
    
    # Fallback to nearest if linear fails on collinear points (rare, but safe)
    if np.any(np.isnan(dense_scale_map)):
        dense_scale_map = griddata(
            points, sparse_scales, (grid_x, grid_y), 
            method='nearest', fill_value=global_median_scale
        )
    
    # Apply the Zonal Scale Map to the entire CNN disparity map
    metric_depth = dense_scale_map / np.clip(disparity, 1e-6, None)
    return metric_depth

def all_in_one_test_with_lidar_2(image_name, cam_name, df_cam, calib_data, sam_processor, sam_model, depth_processor, depth_model, device, seq_dir, generate_sam3_masks, box_padding=0.2):
    print(f"🔬 Launching V2 3D Dense CNN Debugger for {cam_name} -> {image_name}")

    cam_ts = int(image_name.split('.')[0])
    frame_data = df_cam[df_cam['camera_timestamp'] == cam_ts].copy()

    if frame_data.empty:
        print("❌ Error: No bounding box data found.")
        return None, None, None
        
    master_ts = int(frame_data['timestamp'].iloc[0])
    lidar_path = os.path.join(seq_dir, "middle_lidar", f"{master_ts}.npz")
    cam_dir = os.path.join(seq_dir, cam_name)
    full_image_path = os.path.join(cam_dir, image_name)

    undistort_function = calib_data['cameras'][cam_name]['undistort_function']
    raw_img = cv2.imread(full_image_path)
    img_rgb = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
    flat_img = undistort_function(img_rgb)
    pil_image = Image.fromarray(flat_img)
    hsv_image = cv2.cvtColor(flat_img, cv2.COLOR_RGB2HSV)
    img_h, img_w = flat_img.shape[:2]

    # ==========================================
    # 1. LOAD & PROJECT LIDAR TO CAMERA FRAME
    # ==========================================
    lidar_data = np.load(lidar_path)
    pts_raw = np.vstack([lidar_data['x'], lidar_data['y'], lidar_data['z']]).T
    pts_hom = np.hstack((pts_raw, np.ones((pts_raw.shape[0], 1))))
    
    vTl = np.array(calib_data['lidars']['middle_lidar']['vTl'], dtype=np.float64)
    cam_calib = calib_data['cameras'][cam_name]
    cTv = np.array(cam_calib['cTv'], dtype=np.float64)
    K = np.array(cam_calib['K_undistortion'], dtype=np.float64)
    
    cTl = cTv @ vTl
    cam_points = (cTl @ pts_hom.T).T
    
    valid_z = cam_points[:, 2] > 0
    cam_points = cam_points[valid_z]
    pts_raw_z = pts_raw[valid_z]
    
    uv_points = (K @ cam_points[:, :3].T).T
    u = uv_points[:, 0] / uv_points[:, 2]
    v = uv_points[:, 1] / uv_points[:, 2]
    
    valid_uv = (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)
    u_valid = u[valid_uv].astype(int)
    v_valid = v[valid_uv].astype(int)
    cam_z_valid = cam_points[valid_uv, 2]
    
    # We need pts_raw_valid for the sparse LiDAR logic
    pts_raw_valid = pts_raw_z[valid_uv]
    
    print("   🌐 Generating Dense Metric Depth Map from CNN + LiDAR...")
    dense_cam_z = get_dense_metric_depth(flat_img, u_valid, v_valid, cam_z_valid, depth_processor, depth_model, device)
    
    cars = []
    for _, row in frame_data.iterrows():
        track_id = row['track_id']
        true_depth = math.sqrt(row['x_3d']**2 + row['y_3d']**2) if not pd.isna(row['x_3d']) else float('inf')
        cars.append({'track_id': track_id, 'row': row, 'true_depth': true_depth})

    # ==========================================
    # 2. SAM 3.1 INFERENCE + DENSE DEPTH BACK-PROJECTION
    # ==========================================
    inference_targets = [
        {"text": "car taillight", "is_rear": True},
        {"text": "car headlight", "is_rear": False}
    ]
    all_valid_masks, all_generated_masks = [], []
    lTc = np.linalg.inv(cTl)

    for target in inference_targets:
        current_prompt = target["text"]
        is_rear = target["is_rear"]
        print(f"   🧠 Running SAM 3.1 prompt: '{current_prompt}'...")
        try:
            masks, scores = generate_sam3_masks(
                image_path=pil_image, text_prompt=current_prompt, processor=sam_processor, 
                model=sam_model, device=device, conf_threshold=0.5, mask_threshold=0.8
            )
            if len(masks) > 0:
                for mask, score in zip(masks, scores):
                    original_mask_np = mask.cpu().numpy().astype(np.uint8)
                    all_generated_masks.append(original_mask_np)
                    
                    # 💥 Shatter the mask into disjoint islands to prevent centroid averaging!
                    num_labels, labels = cv2.connectedComponents(original_mask_np)
                    
                    for label_id in range(1, num_labels): # Skip 0 (background)
                        mask_np = (labels == label_id).astype(np.uint8)
                        total_pixels = mask_np.sum()
                        if total_pixels >= 20:
                            y_indices, x_indices = np.where(mask_np > 0)
                        
                        cx_pixel = int(np.mean(x_indices))
                        cy_pixel = int(np.mean(y_indices))
                        
                        # Use CNN Dense Depth map exclusively
                        mask_depths = dense_cam_z[mask_np > 0]
                        median_cam_z = np.median(mask_depths)
                        logic_used = "Dense CNN"
                            
                        # Mathematically perfect back-projection of the mask's visual center!
                        X_c = (cx_pixel - K[0,2]) * median_cam_z / K[0,0]
                        Y_c = (cy_pixel - K[1,2]) * median_cam_z / K[1,1]
                        cam_point_3d = np.array([X_c, Y_c, median_cam_z, 1.0])
                        median_3d = (lTc @ cam_point_3d)[:3]
                            
                        all_valid_masks.append({
                            'mask_array': mask_np, 'original_mask_array': original_mask_np, 'score': float(score),
                            'total_pixels': int(total_pixels), 'cx': cx_pixel,
                            'cy': cy_pixel, 'is_rear': is_rear,
                            'median_3d': median_3d, 'pts_inside_count': logic_used
                        })
        except Exception as e:
            print(f"   ❌ SAM 3.1 Error: {e}")
 
    # ==========================================
    # 3. 3D BOUNDING BOX ASSOCIATION
    # ==========================================
    track_associations = {car['track_id']: [] for car in cars}
    mask_table_data = []
 
    for mask_idx, m_data in enumerate(all_valid_masks):
        is_rear_target = m_data['is_rear']
        candidate_boxes = []
        fail_reasons = []

        for car in cars:
            row = car['row']
            if m_data['median_3d'] is None:
                continue
                
            V_x, V_y = row['x_3d'], row['y_3d']
            yaw = row['yaw_3d'] if not pd.isna(row['yaw_3d']) else 0.0
            
            W = row.get('width_3d', 2.0)
            L = row.get('length_3d', 5.0)
            
            dx = m_data['median_3d'][0] - V_x
            dy = m_data['median_3d'][1] - V_y
            
            l_x = np.cos(yaw)*dx + np.sin(yaw)*dy
            l_y = -np.sin(yaw)*dx + np.cos(yaw)*dy
            
            pad = box_padding
            if abs(l_x) <= (W/2 + pad) and abs(l_y) <= (L/2 + pad):
                candidate_boxes.append({'car': car, 'l_x': l_x, 'l_y': l_y, 'm_data': m_data})
            else:
                fail_reasons.append(f"ID {car['track_id']} Failed: Mask (x:{l_x:.1f}, y:{l_y:.1f}) outside box.")
                
        target_type = 'REAR' if is_rear_target else 'FRONT'
        if candidate_boxes:
            candidate_boxes.sort(key=lambda x: x['car']['true_depth'])
            winner = candidate_boxes[0]
            
            is_left_vehicle = winner['l_y'] > 0  
            winner['m_data']['is_left_vehicle'] = is_left_vehicle
            track_associations[winner['car']['track_id']].append(winner['m_data'])
            
            mask_table_data.append({
                'Mask ID': mask_idx, 'Target': target_type, 'Winner Track': winner['car']['track_id'],
                'Logic': winner['m_data']['pts_inside_count'], 'Yaw 3D': f"{winner['car']['row']['yaw_3d']:.2f}",
                'LiDAR Points': '-',
                'Local X': f"{winner['l_x']:.2f}", 'Side': 'LEFT' if is_left_vehicle else 'RIGHT'
            })
        else:
            reason_str = " | ".join(fail_reasons) if fail_reasons else "No LiDAR Hit"
            mask_table_data.append({
                'Mask ID': mask_idx, 'Target': target_type, 'Winner Track': 'None',
                'Logic': reason_str, 'Yaw 3D': '-', 'LiDAR Points': m_data.get('pts_inside_count', 0),
                'Local X': '-', 'Side': '-'
            })
            
    print("\n=== Mask 3D Association Table ===")
    df_mask_table = pd.DataFrame(mask_table_data)
    display(df_mask_table)

    # ==========================================
    # 4. PLOT RESULTS & BUILD DATAFRAME
    # ==========================================
    fig, axs = plt.subplots(2, 2, figsize=(24, 20))
    ax1, ax2, ax3, ax4 = axs.flatten()
    fig.suptitle(f"Debug: {cam_name} | {image_name}", fontsize=18, fontweight='bold')
    
    colors = [[0, 1, 0, 0.7], [1, 0, 1, 0.7], [1, 1, 0, 0.7], [1, 0.5, 0, 0.7], [0, 1, 1, 0.7], [1, 0, 0, 0.7]]
    color_map = {car['track_id']: colors[i % len(colors)] for i, car in enumerate(cars)}
 
    ax1.imshow(flat_img)
    ax1.set_title(f"SAM 3.1 Output ({len(all_valid_masks)} Valid Masks)", fontsize=14)
    ax1.axis("off")
    valid_overlay = np.zeros((*flat_img.shape[:2], 4), dtype=np.float32)
    for m_data in all_valid_masks:
        valid_overlay[m_data['mask_array'] > 0] = [0, 1, 1, 0.6] 
    ax1.imshow(valid_overlay)
    
    # Overlap LiDAR points on the 2D Image
    ax1.scatter(u_valid, v_valid, c='red', s=0.5, alpha=0.2)
 
    for car in cars:
        row = car['row']
        t_color = color_map[car['track_id']][:3]
        rect = patches.Rectangle((row['x_min'], row['y_min']), row['x_max'] - row['x_min'], row['y_max'] - row['y_min'], linewidth=1, edgecolor=t_color, facecolor='none', linestyle='dashed')
        ax1.add_patch(rect)
        ax1.text(row['x_min'], row['y_min'] - 5, f"ID: {car['track_id']}", color=t_color, fontsize=10, fontweight='bold', bbox=dict(facecolor='black', alpha=0.6, pad=1, edgecolor='none'))

    ax2.imshow(flat_img)
    ax2.set_title(f"Raw SAM Output ({len(all_generated_masks)} Generated Masks)", fontsize=14)
    ax2.axis("off")
    gen_overlay = np.zeros((*flat_img.shape[:2], 4), dtype=np.float32)
    for mask in all_generated_masks:
        gen_overlay[mask > 0] = [1, 0, 0, 0.6]
    ax2.imshow(gen_overlay)

    ax3.imshow(flat_img)
    ax3.set_title("Phase 2 Classification (Dense 3D Associated)", fontsize=14)
    ax3.axis("off")
    
    metrics_list = []
    raw_pixels_dfs = []  

    for car in cars:
        track_id = car['track_id']
        row = car['row']
        claimed_masks = track_associations[track_id]
        current_color = color_map[track_id]
        edge_color = current_color[:3] 
        
        left_tail_px, left_tail_hsv = 0, (0.0, 0.0, 0.0)
        right_tail_px, right_tail_hsv = 0, (0.0, 0.0, 0.0)
        left_head_px, left_head_hsv = 0, (0.0, 0.0, 0.0)
        right_head_px, right_head_hsv = 0, (0.0, 0.0, 0.0)
        
        left_tail_cx, left_tail_cy = None, None
        right_tail_cx, right_tail_cy = None, None
        left_head_cx, left_head_cy = None, None
        right_head_cx, right_head_cy = None, None

        rect = patches.Rectangle((row['x_min'], row['y_min']), row['x_max'] - row['x_min'], row['y_max'] - row['y_min'], linewidth=3, edgecolor=edge_color, facecolor='none', linestyle='dashed')
        ax3.add_patch(rect)

        if not claimed_masks:
            ax3.text(row['x_min'], row['y_min'] - 5, f"ID: {track_id} | Masks: 0", color='black', fontsize=11, fontweight='bold', bbox=dict(facecolor=edge_color, alpha=0.8, pad=2))
            continue

        claimed_masks.sort(key=lambda x: x['score'], reverse=True)
        assoc_overlay = np.zeros((*flat_img.shape[:2], 4), dtype=np.float32)
        
        def get_metrics(mask_arr):
            pixel_coords = np.where(mask_arr > 0)
            r_pixels = hsv_image[pixel_coords[0], pixel_coords[1]]
            px_count = len(r_pixels)
            avg = tuple(np.mean(r_pixels, axis=0).round(2)) if px_count > 0 else (0.0, 0.0, 0.0)
            return px_count, avg, r_pixels

        left_tail_candidates, right_tail_candidates = [], []
        left_head_candidates, right_head_candidates = [], []

        for single_mask in claimed_masks:
            if single_mask['is_left_vehicle']:
                if single_mask['is_rear']: left_tail_candidates.append(single_mask)
                else: left_head_candidates.append(single_mask)
            else:
                if single_mask['is_rear']: right_tail_candidates.append(single_mask)
                else: right_head_candidates.append(single_mask)

        final_masks_to_process = []
        if left_tail_candidates: final_masks_to_process.append((left_tail_candidates[0], "LEFT", True))
        if left_head_candidates: final_masks_to_process.append((left_head_candidates[0], "LEFT", False))
        if right_tail_candidates: final_masks_to_process.append((right_tail_candidates[0], "RIGHT", True))
        if right_head_candidates: final_masks_to_process.append((right_head_candidates[0], "RIGHT", False))

        for single_mask, side_label, is_rear_target in final_masks_to_process:
            px, hsv, raw_pixels = get_metrics(single_mask['original_mask_array'])
            assoc_overlay[single_mask['original_mask_array'] > 0] = current_color
            
            label_type = "TAILLIGHT" if is_rear_target else "HEADLIGHT"
            if side_label == "LEFT":
                if is_rear_target:
                    left_tail_px, left_tail_hsv = px, hsv
                    left_tail_cx, left_tail_cy = single_mask['cx'], single_mask['cy']
                else:
                    left_head_px, left_head_hsv = px, hsv
                    left_head_cx, left_head_cy = single_mask['cx'], single_mask['cy']
                label = f"LEFT {label_type}"
            else:
                if is_rear_target:
                    right_tail_px, right_tail_hsv = px, hsv
                    right_tail_cx, right_tail_cy = single_mask['cx'], single_mask['cy']
                else:
                    right_head_px, right_head_hsv = px, hsv
                    right_head_cx, right_head_cy = single_mask['cx'], single_mask['cy']
                label = f"RIGHT {label_type}"
                    
            ax3.text(single_mask['cx'], single_mask['cy'], label, color=edge_color, fontsize=10, weight='bold', bbox=dict(facecolor='black', alpha=0.6, pad=1, edgecolor='none'))
            
            if len(raw_pixels) > 0:
                df_pixels = pd.DataFrame(raw_pixels, columns=['H', 'S', 'V'])
                df_pixels['track_id'] = track_id
                df_pixels['side'] = side_label
                raw_pixels_dfs.append(df_pixels)
 
        ax3.imshow(assoc_overlay)
        ax3.text(row['x_min'], row['y_min'] - 5, f"ID: {track_id} | Final Classified", color='black', fontsize=11, fontweight='bold', bbox=dict(facecolor=edge_color, alpha=0.8, pad=2))
        metrics_list.append({'track_id': track_id, 
                             'left_tail_px': left_tail_px, 'left_tail_hsv': left_tail_hsv, 'left_tail_cx': left_tail_cx, 'left_tail_cy': left_tail_cy,
                             'right_tail_px': right_tail_px, 'right_tail_hsv': right_tail_hsv, 'right_tail_cx': right_tail_cx, 'right_tail_cy': right_tail_cy,
                             'left_head_px': left_head_px, 'left_head_hsv': left_head_hsv, 'left_head_cx': left_head_cx, 'left_head_cy': left_head_cy,
                             'right_head_px': right_head_px, 'right_head_hsv': right_head_hsv, 'right_head_cx': right_head_cx, 'right_head_cy': right_head_cy})
 
    # ==========================================
    # 5. BIRD'S EYE VIEW PLOT
    # ==========================================
    ax4.set_title("Bird's Eye View (3D X-Y Plane)", fontsize=14)
    ax4.set_xlabel("X (meters)")
    ax4.set_ylabel("Y (meters)")
    ax4.grid(True, linestyle='--', alpha=0.5)
    ax4.set_aspect('equal', adjustable='datalim')
    
    # Overlap LiDAR points in the 3D BEV (using only points in camera FOV to avoid clutter)
    # ax4.scatter(pts_raw_valid[:, 0], pts_raw_valid[:, 1], c='gray', s=1, alpha=0.3, label='LiDAR Points')
    
    ax4.plot(0, 0, marker='^', color='black', markersize=15, label='Ego Vehicle')
    
    for car in cars:
        row = car['row']
        t_color = color_map[car['track_id']][:3]
        
        V_x, V_y = row['x_3d'], row['y_3d']
        yaw = row['yaw_3d'] if not pd.isna(row['yaw_3d']) else 0.0
        W = row.get('width_3d', 2.0)
        L = row.get('length_3d', 5.0)
        
        c_x = [-W/2, W/2, W/2, -W/2]
        c_y = [L/2, L/2, -L/2, -L/2]
        
        box_pts = []
        for cx, cy in zip(c_x, c_y):
            rx = np.cos(yaw)*cx - np.sin(yaw)*cy
            ry = np.sin(yaw)*cx + np.cos(yaw)*cy
            box_pts.append([V_x + rx, V_y + ry])
            
        box_pts.append(box_pts[0]) 
        box_pts = np.array(box_pts)
        
        ax4.plot(box_pts[:,0], box_pts[:,1], color=t_color, linewidth=2, label=f'Track {car["track_id"]}')
        ax4.plot(V_x, V_y, marker='x', color=t_color, markersize=8)
        ax4.text(V_x, V_y, f" {car['track_id']}", fontsize=10, weight='bold')

    for mask_idx, m_data in enumerate(all_valid_masks):
        if m_data['median_3d'] is not None:
            m_x, m_y = m_data['median_3d'][0], m_data['median_3d'][1]
            m_color = 'red' if m_data['is_rear'] else 'gold'
            ax4.plot(m_x, m_y, marker='o', color=m_color, markersize=10, markeredgecolor='black')
            ax4.text(m_x+0.5, m_y+0.5, f"M{mask_idx}", fontsize=9, weight='bold')

    handles, labels = ax4.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax4.legend(by_label.values(), by_label.keys(), loc='upper right')

    plt.tight_layout()
    plt.show()
    
    df_raw_pixels = pd.concat(raw_pixels_dfs, ignore_index=True) if raw_pixels_dfs else pd.DataFrame(columns=['track_id', 'side', 'H', 'S', 'V'])
    return pd.DataFrame(metrics_list), df_raw_pixels, df_mask_table

def compare_raw_depth_vs_lidar(image_name, cam_name, df_cam, calib_data, depth_model, device, seq_dir):
    """
    Diagnostic tool to compare the raw Foundation Model depth (DA3) directly against physical LiDAR ground truth.
    Uses a simple global median scale (no Zonal warping) to expose the model's true underlying structural accuracy.
    """
    print(f"🔬 Launching Depth Accuracy Analysis for {image_name}")
    
    cam_ts = int(image_name.split('.')[0])
    frame_data = df_cam[df_cam['camera_timestamp'] == cam_ts].copy()
    if frame_data.empty:
        print("❌ No data for this frame.")
        return
        
    master_ts = int(frame_data['timestamp'].iloc[0])
    lidar_path = os.path.join(seq_dir, "middle_lidar", f"{master_ts}.npz")
    cam_dir = os.path.join(seq_dir, cam_name)
    full_image_path = os.path.join(cam_dir, image_name)

    undistort_function = calib_data['cameras'][cam_name]['undistort_function']
    raw_img = cv2.imread(full_image_path)
    img_rgb = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
    flat_img = undistort_function(img_rgb)
    img_h, img_w = flat_img.shape[:2]

    # 1. Get LiDAR points
    lidar_data = np.load(lidar_path)
    pts_raw = np.vstack([lidar_data['x'], lidar_data['y'], lidar_data['z']]).T
    pts_hom = np.hstack((pts_raw, np.ones((pts_raw.shape[0], 1))))
    
    vTl = np.array(calib_data['lidars']['middle_lidar']['vTl'], dtype=np.float64)
    cam_calib = calib_data['cameras'][cam_name]
    cTv = np.array(cam_calib['cTv'], dtype=np.float64)
    K = np.array(cam_calib['K_undistortion'], dtype=np.float64)
    
    cam_points = ((cTv @ vTl) @ pts_hom.T).T
    valid_z = cam_points[:, 2] > 0
    cam_points = cam_points[valid_z]
    
    uv_points = (K @ cam_points[:, :3].T).T
    u = uv_points[:, 0] / uv_points[:, 2]
    v = uv_points[:, 1] / uv_points[:, 2]
    
    valid_uv = (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)
    u_valid, v_valid = u[valid_uv].astype(int), v[valid_uv].astype(int)
    true_z = cam_points[valid_uv, 2]

    # 2. Get DA3 Raw Depth
    with torch.no_grad():
        if hasattr(depth_model, 'infer_image'):
            raw_depth = depth_model.infer_image(flat_img)
        elif hasattr(depth_model, 'inference'):
            pred = depth_model.inference([flat_img])
            raw_depth = pred.depth[0] if hasattr(pred, 'depth') else pred[0]
            
    if raw_depth.shape[:2] != (img_h, img_w):
        disparity = cv2.resize(raw_depth, (img_w, img_h), interpolation=cv2.INTER_CUBIC)
    else:
        disparity = raw_depth

    # 3. Apply a single Global Scale
    disp_sampled = disparity[v_valid, u_valid]
    valid_disp = disp_sampled > 1e-6
    true_z = true_z[valid_disp]
    disp_sampled = disp_sampled[valid_disp]
    u_val = u_valid[valid_disp]
    v_val = v_valid[valid_disp]
    
    global_scale = np.median(true_z * disp_sampled)
    global_metric_depth = global_scale / np.clip(disparity, 1e-6, None)
    predicted_z_global = global_metric_depth[v_val, u_val]
    
    # 4. Apply Zonal Scale (Griddata Interpolation)
    sparse_scales = true_z * disp_sampled
    from scipy.interpolate import griddata
    grid_x, grid_y = np.meshgrid(np.arange(img_w), np.arange(img_h))
    points = np.vstack((u_val, v_val)).T
    
    zonal_scale_map = griddata(
        points, sparse_scales, (grid_x, grid_y), 
        method='linear', fill_value=global_scale
    )
    if np.any(np.isnan(zonal_scale_map)):
        zonal_scale_map = griddata(points, sparse_scales, (grid_x, grid_y), method='nearest', fill_value=global_scale)
        
    zonal_metric_depth = zonal_scale_map / np.clip(disparity, 1e-6, None)
    predicted_z_zonal = zonal_metric_depth[v_val, u_val]
    
    # 4.5 Apply Global Scale + Shift (Using f_x from Camera Projection Matrix)
    f_x = K[0, 0]
    # Solve: f_x / True_Z = s * disparity + t
    s, t = np.polyfit(disp_sampled, f_x / true_z, 1)
    
    # Apply to entire map
    global_shift_depth = f_x / (s * np.clip(disparity, 1e-6, None) + t)
    # Prevent negative depths if shift is large
    global_shift_depth = np.clip(global_shift_depth, 0.1, 200.0)
    predicted_z_shift = global_shift_depth[v_val, u_val]
    
    # 5. Calculate Errors
    raw_depth = 1.0 / disp_sampled
    error_pct_raw = (np.abs(raw_depth - true_z) / true_z) * 100
    mae_raw = np.mean(np.abs(raw_depth - true_z))
    
    error_pct_global = (np.abs(predicted_z_global - true_z) / true_z) * 100
    mae_global = np.mean(np.abs(predicted_z_global - true_z))
    
    error_pct_shift = (np.abs(predicted_z_shift - true_z) / true_z) * 100
    mae_shift = np.mean(np.abs(predicted_z_shift - true_z))
    
    error_pct_zonal = (np.abs(predicted_z_zonal - true_z) / true_z) * 100
    mae_zonal = np.mean(np.abs(predicted_z_zonal - true_z))
    
    # Plotting
    fig, axs = plt.subplots(5, 2, figsize=(24, 40))
    fig.suptitle(f"RAW vs GLOBAL vs SHIFT vs ZONAL Scaling | {cam_name}", fontsize=18, fontweight='bold')
    
    # --- RAW ---
    ax0_0 = axs[0, 0]
    im0 = ax0_0.imshow(disparity, cmap='turbo')
    ax0_0.set_title("RAW DA3 Disparity Map", fontsize=14)
    plt.colorbar(im0, ax=ax0_0, label='Relative Inverse Depth')
    ax0_0.axis('off')
    
    ax0_1 = axs[0, 1]
    ax0_1.scatter(true_z, raw_depth, s=2, alpha=0.3, color='purple')
    ax0_1.set_xlabel("True Physical Depth (m)")
    ax0_1.set_ylabel("Raw Relative Depth (1 / Disparity)")
    ax0_1.set_title("RAW Correlation (Before ANY Scaling)", fontsize=14)
    ax0_1.grid(True, alpha=0.3)
    
    # --- RAW ERROR ---
    ax1_0 = axs[1, 0]
    ax1_0.imshow(flat_img)
    sc1 = ax1_0.scatter(u_val, v_val, c=error_pct_raw, cmap='RdYlGn_r', s=5, alpha=0.8, vmin=0, vmax=100)
    ax1_0.set_title("RAW DEPTH: Error Deviation (%)", fontsize=14)
    plt.colorbar(sc1, ax=ax1_0, label='Absolute Error (%)')
    ax1_0.axis('off')
    
    ax1_1 = axs[1, 1]
    ax1_1.scatter(true_z, raw_depth, s=2, alpha=0.3, color='orange')
    ax1_1.plot([0, max(true_z)], [0, max(true_z)], 'r--', linewidth=2)
    ax1_1.set_xlabel("True Physical Depth (m)")
    ax1_1.set_ylabel("Raw Relative Depth (m)")
    ax1_1.set_title(f"RAW DEPTH Accuracy\nMAE: {mae_raw:.2f}m", fontsize=14)
    ax1_1.grid(True, alpha=0.3)
    
    # --- GLOBAL ---
    ax2_0 = axs[2, 0]
    ax2_0.imshow(flat_img)
    sc2 = ax2_0.scatter(u_val, v_val, c=error_pct_global, cmap='RdYlGn_r', s=5, alpha=0.8, vmin=0, vmax=100)
    ax2_0.set_title("GLOBAL SCALE: Error Deviation (%)", fontsize=14)
    plt.colorbar(sc2, ax=ax2_0, label='Absolute Error (%)')
    ax2_0.axis('off')
    
    ax2_1 = axs[2, 1]
    ax2_1.scatter(true_z, predicted_z_global, s=2, alpha=0.3, color='blue')
    ax2_1.plot([0, max(true_z)], [0, max(true_z)], 'r--', linewidth=2)
    ax2_1.set_xlabel("True Physical Depth (m)")
    ax2_1.set_ylabel("Predicted Depth (m)")
    ax2_1.set_title(f"GLOBAL SCALE Accuracy\nMAE: {mae_global:.2f}m", fontsize=14)
    ax2_1.grid(True, alpha=0.3)
    
    # --- GLOBAL + SHIFT (f_x) ---
    ax3_0 = axs[3, 0]
    ax3_0.imshow(flat_img)
    sc3 = ax3_0.scatter(u_val, v_val, c=error_pct_shift, cmap='RdYlGn_r', s=5, alpha=0.8, vmin=0, vmax=100)
    ax3_0.set_title("GLOBAL SCALE + SHIFT (f_x): Error Deviation (%)", fontsize=14)
    plt.colorbar(sc3, ax=ax3_0, label='Absolute Error (%)')
    ax3_0.axis('off')
    
    ax3_1 = axs[3, 1]
    ax3_1.scatter(true_z, predicted_z_shift, s=2, alpha=0.3, color='magenta')
    ax3_1.plot([0, max(true_z)], [0, max(true_z)], 'r--', linewidth=2)
    ax3_1.set_xlabel("True Physical Depth (m)")
    ax3_1.set_ylabel("Predicted Depth (m)")
    ax3_1.set_title(f"GLOBAL SCALE + SHIFT Accuracy\nMAE: {mae_shift:.2f}m", fontsize=14)
    ax3_1.grid(True, alpha=0.3)
    
    # --- ZONAL ---
    ax4_0 = axs[4, 0]
    ax4_0.imshow(flat_img)
    sc4 = ax4_0.scatter(u_val, v_val, c=error_pct_zonal, cmap='RdYlGn_r', s=5, alpha=0.8, vmin=0, vmax=100)
    ax4_0.set_title("ZONAL SCALE: Error Deviation (%)", fontsize=14)
    plt.colorbar(sc4, ax=ax4_0, label='Absolute Error (%)')
    ax4_0.axis('off')
    
    ax4_1 = axs[4, 1]
    ax4_1.scatter(true_z, predicted_z_zonal, s=2, alpha=0.3, color='green')
    ax4_1.plot([0, max(true_z)], [0, max(true_z)], 'r--', linewidth=2)
    ax4_1.set_xlabel("True Physical Depth (m)")
    ax4_1.set_ylabel("Predicted Depth (m)")
    ax4_1.set_title(f"ZONAL SCALE Accuracy\nMAE: {mae_zonal:.2f}m", fontsize=14)
    ax4_1.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()


def all_in_one_test_fused(image_name, cam_name, df_cam, calib_data, sam_processor, sam_model, depth_processor, depth_model, device, seq_dir, generate_sam3_masks, box_padding=0.2):
    print(f"🔬 Launching Fused 2D/3D Debugger for {cam_name} -> {image_name}")
    import os, cv2, ast, math
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    from PIL import Image
    from IPython.display import display
    from cnn_dense_depth import get_dense_metric_depth

    # Setup
    cam_ts = int(image_name.split('.')[0])
    frame_data = df_cam[df_cam['camera_timestamp'] == cam_ts].copy()

    if frame_data.empty:
        print("❌ Error: No bounding box data found.")
        return None, None, None
        
    cam_dir = os.path.join(seq_dir, cam_name)
    full_image_path = os.path.join(cam_dir, image_name)

    if not os.path.exists(full_image_path):
        print("❌ Error: Image not found.")
        return None, None, None

    undistort_function = calib_data['cameras'][cam_name]['undistort_function']
    raw_img = cv2.imread(full_image_path)
    img_rgb = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
    flat_img = undistort_function(img_rgb)
    pil_image = Image.fromarray(flat_img)
    hsv_image = cv2.cvtColor(flat_img, cv2.COLOR_RGB2HSV)

    # 1. SETUP LIDAR AND DEPTH
    master_ts = int(frame_data['timestamp'].iloc[0])
    lidar_path = os.path.join(seq_dir, "middle_lidar", f"{master_ts}.npz")
    if not os.path.exists(lidar_path):
        print(f"❌ Error: LiDAR file not found at {lidar_path}")
        return None, None, None
        
    lidar_data = np.load(lidar_path)
    pts_raw = np.vstack([lidar_data['x'], lidar_data['y'], lidar_data['z']]).T
    pts_hom = np.hstack((pts_raw, np.ones((pts_raw.shape[0], 1))))
    
    vTl = np.array(calib_data['lidars']['middle_lidar']['vTl'], dtype=np.float64)
    cam_calib = calib_data['cameras'][cam_name]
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
    
    h, w = flat_img.shape[:2]
    u = np.round(img_pts[:, 0]).astype(int)
    v = np.round(img_pts[:, 1]).astype(int)
    cam_z = cam_points[:, 2]
    
    valid_uv = (u >= 0) & (u < w) & (v >= 0) & (v < h)
    u_valid = u[valid_uv]
    v_valid = v[valid_uv]
    cam_z_valid = cam_z[valid_uv]
    
    print("   🌐 Generating Dense Metric Depth Map from CNN...")
    dense_cam_z = get_dense_metric_depth(flat_img, u_valid, v_valid, cam_z_valid, depth_processor, depth_model, device)

    # 2. PRECOMPUTE CAR GEOMETRIES
    side_cameras = ['left_camera', 'right_camera']
    cars = []
    
    for _, row in frame_data.iterrows():
        track_id = row['track_id']
        if cam_name in side_cameras:
            true_depth = abs(row['x_3d']) if 'x_3d' in row and not pd.isna(row['x_3d']) else float('inf')
        else:
            true_depth = abs(row['y_3d']) if 'y_3d' in row and not pd.isna(row['y_3d']) else float('inf')
            
        car = {
            'track_id': track_id, 'row': row, 'true_depth': true_depth,
            'yaw_3d': row.get('yaw_3d', None),
            'front_mask': np.zeros((h, w), dtype=np.uint8),
            'rear_mask': np.zeros((h, w), dtype=np.uint8),
            'front_hull': None, 'rear_hull': None
        }
        
        xmin, ymin = int(row['x_min']), int(row['y_min'])
        xmax, ymax = int(row['x_max']), int(row['y_max'])
        
        for f_type in ['front', 'rear']:
            c_str = row.get(f"{f_type}_corners_2d", None)
            valid = False
            if type(c_str) != float and c_str is not None:
                pts = np.array(ast.literal_eval(c_str)) if isinstance(c_str, str) else np.array(c_str)
                if len(pts) > 0:
                    hull = cv2.convexHull(pts.astype(np.int32))
                    cv2.fillPoly(car[f"{f_type}_mask"], [hull], 1)
                    car[f"{f_type}_hull"] = hull
                    valid = True
            if not valid:
                cv2.rectangle(car[f"{f_type}_mask"], (xmin, ymin), (xmax, ymax), 1, -1)
        cars.append(car)

    # 3. SAM 3.1 INFERENCE
    inference_targets = [
        {"text": "car taillight", "is_rear": True},
        {"text": "car headlight", "is_rear": False}
    ]

    all_valid_masks = []
    all_generated_masks = []
    
    for target in inference_targets:
        current_prompt = target["text"]
        is_rear = target["is_rear"]
        print(f"   🧠 Running SAM 3.1 prompt: '{current_prompt}'...")
        try:
            masks, scores = generate_sam3_masks(
                image_path=pil_image, text_prompt=current_prompt, processor=sam_processor, 
                model=sam_model, device=device, conf_threshold=0.5, mask_threshold=0.8
            )
            if len(masks) > 0:
                for mask, score in zip(masks, scores):
                    original_mask_np = mask.cpu().numpy().astype(np.uint8)
                    all_generated_masks.append(original_mask_np)
                    
                    num_labels, labels = cv2.connectedComponents(original_mask_np)
                    for label_id in range(1, num_labels):
                        mask_np = (labels == label_id).astype(np.uint8)
                        total_pixels = mask_np.sum()
                        if total_pixels >= 20:
                            y_indices, x_indices = np.where(mask_np > 0)
                            cx_pixel = int(np.mean(x_indices))
                            cy_pixel = int(np.mean(y_indices))
                            
                            mask_depths = dense_cam_z[mask_np > 0]
                            median_cam_z = np.median(mask_depths)
                            logic_used = "Dense CNN"
                                
                            X_c = (cx_pixel - K[0,2]) * median_cam_z / K[0,0]
                            Y_c = (cy_pixel - K[1,2]) * median_cam_z / K[1,1]
                            cam_point_3d = np.array([X_c, Y_c, median_cam_z, 1.0])
                            median_3d = (lTc @ cam_point_3d)[:3]
                                
                            all_valid_masks.append({
                                'mask_array': mask_np, 'original_mask_array': original_mask_np, 'score': float(score),
                                'total_pixels': int(total_pixels), 'cx': cx_pixel, 'cy': cy_pixel, 
                                'is_rear': is_rear, 'median_3d': median_3d, 'pts_inside_count': logic_used
                            })
        except Exception as e:
            print(f"   ❌ SAM 3.1 Error: {e}")

    # 4. ASSOCIATION (FUSED LOGIC)
    track_associations = {car['track_id']: [] for car in cars}
    mask_table_data = []
    
    containment_threshold = 0.50  
    min_ratio_parallel, max_ratio_parallel = 0.002, 0.30
    min_ratio_perp, max_ratio_perp = 0.001, 0.05
    
    for mask_idx, m_data in enumerate(all_valid_masks):
        mask = m_data['mask_array']
        total_pixels = m_data['total_pixels']
        is_rear_target = m_data['is_rear']
        target_type = 'REAR' if is_rear_target else 'FRONT'
        median_3d = m_data['median_3d']
        
        candidates_2d = []
        candidates_3d = []
        
        for car in cars:
            row = car['row']
            # --- 2D Logic Check ---
            xmin, ymin = int(row['x_min']), int(row['y_min'])
            xmax, ymax = int(row['x_max']), int(row['y_max'])
            
            y1, y2 = max(0, ymin), min(mask.shape[0], ymax)
            x1, x2 = max(0, xmin), min(mask.shape[1], xmax)
            mask_inside_box = mask[y1:y2, x1:x2]
            pixels_in_box = mask_inside_box.sum()
            
            containment_ratio = pixels_in_box / total_pixels if total_pixels > 0 else 0
            
            if pixels_in_box > 0:
                box_area = (xmax - xmin) * (ymax - ymin)
                area_ratio = total_pixels / box_area if box_area > 0 else 0
                yaw_val = car['yaw_3d']
                yaw = yaw_val if yaw_val is not None and not pd.isna(yaw_val) else 0.0
                if cam_name in side_cameras:
                    perp_factor = abs(math.sin(yaw))
                else:
                    perp_factor = abs(math.cos(yaw))
                    
                dynamic_min_ratio = min_ratio_parallel * (1 - perp_factor) + min_ratio_perp * perp_factor
                dynamic_max_ratio = max_ratio_parallel * (1 - perp_factor) + max_ratio_perp * perp_factor
                
                passed_containment = containment_ratio >= containment_threshold
                passed_area_ratio = dynamic_min_ratio <= area_ratio <= dynamic_max_ratio
                
                if passed_containment and passed_area_ratio:
                    candidates_2d.append({'car': car, 'containment': containment_ratio, 'pixels_in_box': pixels_in_box})
            
            # --- 3D Logic Check ---
            if median_3d is not None:
                V_x, V_y = row['x_3d'], row['y_3d']
                yaw_val = row['yaw_3d'] if not pd.isna(row['yaw_3d']) else 0.0
                W = row.get('width_3d', 2.0)
                L = row.get('length_3d', 5.0)
                
                dx = median_3d[0] - V_x
                dy = median_3d[1] - V_y
                l_x = np.cos(yaw_val)*dx + np.sin(yaw_val)*dy
                l_y = -np.sin(yaw_val)*dx + np.cos(yaw_val)*dy
                
                if abs(l_x) <= (W/2 + box_padding) and abs(l_y) <= (L/2 + box_padding):
                    candidates_3d.append({'car': car, 'l_x': l_x, 'l_y': l_y})

        # --- Case Resolution ---
        ids_2d = [c['car']['track_id'] for c in candidates_2d]
        ids_3d = [c['car']['track_id'] for c in candidates_3d]
        unique_track_ids = set(ids_2d + ids_3d)
        num_candidates = len(unique_track_ids)
        
        winner_car = None
        state_tag = 2
        logic_str = "None"
        is_left_vehicle = False
        
        if num_candidates == 0:
            # Case C
            state_tag = 2
            logic_str = "Case C (Unmatched)"
            
        elif num_candidates == 1:
            # Case A
            track_id = list(unique_track_ids)[0]
            if track_id in ids_3d:
                state_tag = 1
                c3d = next(c for c in candidates_3d if c['car']['track_id'] == track_id)
                winner_car = c3d['car']
                logic_str = "Case A (3D Single)"
                is_left_vehicle = c3d['l_y'] > 0  # 3D assignment
            else:
                state_tag = 0
                c2d = next(c for c in candidates_2d if c['car']['track_id'] == track_id)
                winner_car = c2d['car']
                logic_str = "Case A (2D Single)"
                
                # 2D assignment logic
                row = winner_car['row']
                c_str = row.get("rear_corners_2d" if is_rear_target else "front_corners_2d", None)
                valid_corners = False
                vehicle_left_cx, vehicle_right_cx = None, None
                if type(c_str) != float and c_str is not None:
                    try:
                        pts = np.array(ast.literal_eval(c_str)) if isinstance(c_str, str) else np.array(c_str)
                        if len(pts) == 4:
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
                    dist_to_vehicle_left = abs(m_data['cx'] - vehicle_left_cx)
                    dist_to_vehicle_right = abs(m_data['cx'] - vehicle_right_cx)
                    is_left_vehicle = dist_to_vehicle_left < dist_to_vehicle_right
                else:
                    if is_rear_target and 'rear_cx' in row and not pd.isna(row['rear_cx']): face_cx = row['rear_cx']
                    elif not is_rear_target and 'front_cx' in row and not pd.isna(row['front_cx']): face_cx = row['front_cx']
                    else: face_cx = row['center_x']
                    is_on_left_screen = m_data['cx'] < face_cx
                    is_left_vehicle = (is_on_left_screen and is_rear_target) or (not is_on_left_screen and not is_rear_target)
                    
        elif num_candidates > 1:
            # Case B
            if len(candidates_3d) > 0:
                # Use strictly 3D logic
                candidates_3d.sort(key=lambda x: x['car']['true_depth'])
                winner = candidates_3d[0]
                winner_car = winner['car']
                state_tag = 1  
                logic_str = f"Case B (3D Winner of {len(candidates_3d)})"
                is_left_vehicle = winner['l_y'] > 0
            else:
                # Based on user feedback: "fall back is not needed". Drop it.
                state_tag = 2
                logic_str = "Case B (No 3D Candidates -> Dropped)"
                
        # Register Winner
        if winner_car is not None:
            m_data['is_left_vehicle'] = is_left_vehicle
            m_data['state_tag'] = state_tag
            track_associations[winner_car['track_id']].append(m_data)
            
            mask_table_data.append({
                'Mask ID': mask_idx, 'Target': target_type, 'Winner Track': winner_car['track_id'],
                'Logic': logic_str, 'State': state_tag, 'Pixels in Polygon': containment_ratio*total_pixels if 'containment_ratio' in locals() else 0,
                'Total Pixels': total_pixels, 'Depth': f"{winner_car['true_depth']:.2f}"
            })
        else:
            print(f"❌ Mask {mask_idx} ({target_type}) -> Rejected: {logic_str}")
            mask_table_data.append({
                'Mask ID': mask_idx, 'Target': target_type, 'Winner Track': 'None',
                'Logic': logic_str, 'State': state_tag, 'Pixels in Polygon': 0, 
                'Total Pixels': total_pixels, 'Depth': '-'
            })

    print("\n=== Mask Association Table ===")
    df_mask_table = pd.DataFrame(mask_table_data)
    display(df_mask_table)

    # 5. ASSIGNMENT (LEFT/RIGHT) & PLOTTING
    fig, (ax1, ax2, ax3, ax4) = plt.subplots(1, 4, figsize=(48, 10))
    fig.suptitle(f"Fused Debug: {cam_name} | {image_name}", fontsize=16, fontweight='bold')
    
    colors = [[0, 1, 0, 0.7], [1, 0, 1, 0.7], [1, 1, 0, 0.7], [1, 0.5, 0, 0.7], [0, 1, 1, 0.7], [1, 0, 0, 0.7]]
    color_map = {car['track_id']: colors[i % len(colors)] for i, car in enumerate(cars)}

    # Plot 1: SAM 3 Output overlay
    ax1.imshow(flat_img)
    ax1.set_title(f"SAM 3.1 Output ({len(all_valid_masks)} Valid Masks)", fontsize=14)
    ax1.axis("off")
    valid_overlay = np.zeros((*flat_img.shape[:2], 4), dtype=np.float32)
    for m_data in all_valid_masks:
        valid_overlay[m_data['mask_array'] > 0] = [0, 1, 1, 0.6] 
    ax1.imshow(valid_overlay)
    
    for car in cars:
        row = car['row']
        t_color = color_map[car['track_id']][:3]
        rect = patches.Rectangle((row['x_min'], row['y_min']), row['x_max'] - row['x_min'], row['y_max'] - row['y_min'], linewidth=1, edgecolor=t_color, facecolor='none', linestyle='dashed')
        ax1.add_patch(rect)
        ax1.text(row['x_min'], row['y_min'] - 5, f"ID: {car['track_id']}", color=t_color, fontsize=10, fontweight='bold', bbox=dict(facecolor='black', alpha=0.6, pad=1, edgecolor='none'))

    # Plot 2: Raw Generated Masks
    ax2.imshow(flat_img)
    ax2.set_title(f"Raw SAM Output ({len(all_generated_masks)} Generated Masks)", fontsize=14)
    ax2.axis("off")
    gen_overlay = np.zeros((*flat_img.shape[:2], 4), dtype=np.float32)
    for mask in all_generated_masks:
        gen_overlay[mask > 0] = [1, 0, 0, 0.6]
    ax2.imshow(gen_overlay)

    # Plot 3 & Plot 4 Setup
    ax3.imshow(flat_img)
    ax3.set_title("Fused Phase 2 Classification", fontsize=14)
    ax3.axis("off")
    
    ax4.set_title("3D Local Projection (BEV)", fontsize=14)
    ax4.set_facecolor('black')
    ax4.set_xlabel('X (Lateral in m)')
    ax4.set_ylabel('Y (Longitudinal in m)')
    ax4.grid(True, color='gray', linestyle='--', alpha=0.5)
    ax4.axis('equal')

    metrics_list = []
    raw_pixels_dfs = []  
    assoc_overlay = np.zeros((*flat_img.shape[:2], 4), dtype=np.float32)

    def get_metrics(mask_arr):
        pixel_coords = np.where(mask_arr > 0)
        r_pixels = hsv_image[pixel_coords[0], pixel_coords[1]]
        px_count = len(r_pixels)
        avg = tuple(np.mean(r_pixels, axis=0).round(2)) if px_count > 0 else (0.0, 0.0, 0.0)
        return px_count, avg, r_pixels

    for car in cars:
        track_id = car['track_id']
        row = car['row']
        claimed_masks = track_associations[track_id]
        current_color = color_map[track_id]
        edge_color = current_color[:3] 
        t_color = edge_color
        
        # BEV Plotting for Car
        V_x, V_y = row['x_3d'], row['y_3d']
        yaw = row['yaw_3d'] if not pd.isna(row['yaw_3d']) else 0.0
        W = row.get('width_3d', 2.0)
        L = row.get('length_3d', 5.0)
        
        c_x = [-W/2, W/2, W/2, -W/2]
        c_y = [L/2, L/2, -L/2, -L/2]
        box_pts = []
        for cx, cy in zip(c_x, c_y):
            rx = np.cos(yaw)*cx - np.sin(yaw)*cy
            ry = np.sin(yaw)*cx + np.cos(yaw)*cy
            box_pts.append([V_x + rx, V_y + ry])
        box_pts.append(box_pts[0]) 
        box_pts = np.array(box_pts)
        ax4.plot(box_pts[:,0], box_pts[:,1], color=t_color, linewidth=2, label=f'Track {car["track_id"]}')
        ax4.plot(V_x, V_y, marker='x', color=t_color, markersize=8)
        ax4.text(V_x, V_y, f" {car['track_id']}", fontsize=10, weight='bold')
        
        rect = patches.Rectangle((row['x_min'], row['y_min']), row['x_max'] - row['x_min'], row['y_max'] - row['y_min'], linewidth=3, edgecolor=edge_color, facecolor='none', linestyle='dashed')
        ax3.add_patch(rect)

        if not claimed_masks:
            ax3.text(row['x_min'], row['y_min'] - 5, f"ID: {track_id} | Masks: 0", color='black', fontsize=11, fontweight='bold', bbox=dict(facecolor=edge_color, alpha=0.8, pad=2))
            metrics_list.append({'track_id': track_id, 
                                 'left_tail_px': 0, 'left_tail_hsv': (0.0,0.0,0.0), 'left_tail_cx': None, 'left_tail_cy': None,
                                 'right_tail_px': 0, 'right_tail_hsv': (0.0,0.0,0.0), 'right_tail_cx': None, 'right_tail_cy': None,
                                 'left_head_px': 0, 'left_head_hsv': (0.0,0.0,0.0), 'left_head_cx': None, 'left_head_cy': None,
                                 'right_head_px': 0, 'right_head_hsv': (0.0,0.0,0.0), 'right_head_cx': None, 'right_head_cy': None})
            continue

        claimed_masks.sort(key=lambda x: x['score'], reverse=True)
        left_tail_candidates = []
        right_tail_candidates = []
        left_head_candidates = []
        right_head_candidates = []

        for single_mask in claimed_masks:
            is_rear = single_mask['is_rear']
            is_left_vehicle = single_mask['is_left_vehicle']
            
            # Scatter on BEV
            m3d = single_mask['median_3d']
            ax4.scatter(m3d[0], m3d[1], color=t_color, s=80, marker='o', edgecolors='white', linewidth=2)
            
            if is_left_vehicle:
                if is_rear: left_tail_candidates.append(single_mask)
                else: left_head_candidates.append(single_mask)
            else:
                if is_rear: right_tail_candidates.append(single_mask)
                else: right_head_candidates.append(single_mask)

        # Pick only highest scoring mask for each side
        final_masks_to_process = []
        if left_tail_candidates: final_masks_to_process.append((left_tail_candidates[0], "LEFT", True))
        if left_head_candidates: final_masks_to_process.append((left_head_candidates[0], "LEFT", False))
        if right_tail_candidates: final_masks_to_process.append((right_tail_candidates[0], "RIGHT", True))
        if right_head_candidates: final_masks_to_process.append((right_head_candidates[0], "RIGHT", False))

        left_tail_px, left_tail_hsv, left_tail_cx, left_tail_cy = 0, (0.0,0.0,0.0), None, None
        right_tail_px, right_tail_hsv, right_tail_cx, right_tail_cy = 0, (0.0,0.0,0.0), None, None
        left_head_px, left_head_hsv, left_head_cx, left_head_cy = 0, (0.0,0.0,0.0), None, None
        right_head_px, right_head_hsv, right_head_cx, right_head_cy = 0, (0.0,0.0,0.0), None, None

        for single_mask, side_label, is_rear_target in final_masks_to_process:
            px, hsv, raw_pixels = get_metrics(single_mask['original_mask_array'])
            assoc_overlay[single_mask['original_mask_array'] > 0] = current_color
            
            label_type = "TAILLIGHT" if is_rear_target else "HEADLIGHT"
            state_tag = single_mask['state_tag']
            
            if side_label == "LEFT":
                if is_rear_target:
                    left_tail_px, left_tail_hsv = px, hsv
                    left_tail_cx, left_tail_cy = single_mask['cx'], single_mask['cy']
                else:
                    left_head_px, left_head_hsv = px, hsv
                    left_head_cx, left_head_cy = single_mask['cx'], single_mask['cy']
                label = f"L {label_type} (S{state_tag})"
            else:
                if is_rear_target:
                    right_tail_px, right_tail_hsv = px, hsv
                    right_tail_cx, right_tail_cy = single_mask['cx'], single_mask['cy']
                else:
                    right_head_px, right_head_hsv = px, hsv
                    right_head_cx, right_head_cy = single_mask['cx'], single_mask['cy']
                label = f"R {label_type} (S{state_tag})"
                    
            ax3.text(single_mask['cx'], single_mask['cy'], label, color=edge_color, fontsize=10, weight='bold', bbox=dict(facecolor='black', alpha=0.6, pad=1, edgecolor='none'))
            
            if len(raw_pixels) > 0:
                df_pixels = pd.DataFrame(raw_pixels, columns=['H', 'S', 'V'])
                df_pixels['track_id'] = track_id
                df_pixels['camera_name'] = cam_name
                df_pixels['timestamp'] = cam_ts
                df_pixels['target_type'] = "tail" if is_rear_target else "head"
                df_pixels['side'] = "left" if side_label == "LEFT" else "right"
                df_pixels['state'] = state_tag
                raw_pixels_dfs.append(df_pixels)

        metrics_list.append({'track_id': track_id, 
                             'left_tail_px': left_tail_px, 'left_tail_hsv': left_tail_hsv, 'left_tail_cx': left_tail_cx, 'left_tail_cy': left_tail_cy,
                             'right_tail_px': right_tail_px, 'right_tail_hsv': right_tail_hsv, 'right_tail_cx': right_tail_cx, 'right_tail_cy': right_tail_cy,
                             'left_head_px': left_head_px, 'left_head_hsv': left_head_hsv, 'left_head_cx': left_head_cx, 'left_head_cy': left_head_cy,
                             'right_head_px': right_head_px, 'right_head_hsv': right_head_hsv, 'right_head_cx': right_head_cx, 'right_head_cy': right_head_cy})

    ax3.imshow(assoc_overlay)
    ax4.legend(loc='upper right')
    plt.tight_layout()
    plt.show()

    df_metrics = pd.DataFrame(metrics_list)
    df_metrics.insert(0, 'camera_timestamp', cam_ts)
    df_metrics.insert(1, 'camera_name', cam_name)
    
    df_raw_pixels = pd.concat(raw_pixels_dfs, ignore_index=True) if raw_pixels_dfs else pd.DataFrame()
    return df_metrics, df_raw_pixels, df_mask_table
