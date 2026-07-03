import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from tqdm import tqdm
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
import re 

def compute_centroid(mask):
    """Calculates the geometric center (x, y) of a boolean mask."""
    y_coords, x_coords = np.nonzero(mask)
    if len(x_coords) == 0 or len(y_coords) == 0:
        return None
    return (np.mean(x_coords), np.mean(y_coords))

def enforce_temporal_consistency_with_memory(df_results, max_distance_pixels=75, max_patience=3):
    """
    Hungarian Algorithm tracker upgraded with 'Ghost State' memory.
    Lost tracks are kept alive for `max_patience` frames at their last known location
    to bridge temporary occlusions or SAM flickering.
    """
    print("="*60)
    print(f"🔗 STARTING TRACKER (HUNGARIAN + MEMORY: {max_patience} Frames)")
    print("="*60)
    
    df_tracked = df_results.copy()
    df_tracked['tracked_part_id'] = None
    
    grouped = df_tracked.groupby(['camera', 'track_id'])
    
    for (cam, track_id), group in tqdm(grouped, desc="Tracking Vehicles"):
        timestamps = sorted(group['timestamp'].unique())
        
        # Memory Dictionary Structure: 
        # { 'part0': {'centroid': (x, y), 'missing_frames': 0} }
        active_tracks = {}
        global_part_counter = 0 
        
        for ts in timestamps:
            current_frame_rows = group[group['timestamp'] == ts]
            
            # 1. Calculate current centroids
            current_centroids = {}
            for idx, row in current_frame_rows.iterrows():
                try:
                    mask_array = np.load(str(row['mask_path']))['mask'].astype(bool)
                    centroid = compute_centroid(mask_array)
                    if centroid is not None:
                        current_centroids[idx] = centroid
                except Exception:
                    pass
            
            assigned_current_idxs = set()
            matched_prev_names = set()
            
            # 2. HUNGARIAN ASSIGNMENT LOGIC
            if active_tracks and current_centroids:
                # Extract from active memory (includes "Ghost" tracks)
                prev_names = list(active_tracks.keys())
                prev_points = [active_tracks[k]['centroid'] for k in prev_names]
                
                curr_idxs = list(current_centroids.keys())
                curr_points = list(current_centroids.values())
                
                # Build Cost Matrix
                cost_matrix = cdist(prev_points, curr_points, metric='euclidean')
                row_inds, col_inds = linear_sum_assignment(cost_matrix)
                
                # Apply optimal matches
                for r, c in zip(row_inds, col_inds):
                    if cost_matrix[r, c] < max_distance_pixels:
                        matched_prev_name = prev_names[r]
                        matched_curr_idx = curr_idxs[c]
                        
                        # Link the ID in the dataframe
                        df_tracked.at[matched_curr_idx, 'tracked_part_id'] = matched_prev_name
                        
                        # 🚨 Reset missing counter and update to new location
                        active_tracks[matched_prev_name]['centroid'] = current_centroids[matched_curr_idx]
                        active_tracks[matched_prev_name]['missing_frames'] = 0
                        
                        assigned_current_idxs.add(matched_curr_idx)
                        matched_prev_names.add(matched_prev_name)
            
            # 3. 🚨 THE MEMORY MANAGER: Handle tracks that weren't found
            # We must iterate over a list() copy of keys because we might delete items
            for prev_name in list(active_tracks.keys()):
                if prev_name not in matched_prev_names:
                    active_tracks[prev_name]['missing_frames'] += 1
                    
                    # If it has been missing for too long, kill the track permanently
                    if active_tracks[prev_name]['missing_frames'] > max_patience:
                        del active_tracks[prev_name]
                        
            # 4. Handle newly appearing headlights
            for curr_idx, curr_c in current_centroids.items():
                if curr_idx not in assigned_current_idxs:
                    part_name = f"part{global_part_counter}"
                    df_tracked.at[curr_idx, 'tracked_part_id'] = part_name
                    
                    # Register new track into memory
                    active_tracks[part_name] = {'centroid': curr_c, 'missing_frames': 0}
                    global_part_counter += 1 
                    
    return df_tracked

##Funtion to get diagnois

def print_tracking_timeline(df_tracked, target_camera, target_track):
    """Prints a chronological timeline of when each tracked part appeared and disappeared."""
    print("="*50)
    print(f"⏱️ TIMELINE FOR TRACK {target_track} ({target_camera})")
    print("="*50)
    
    target_car = df_tracked[
        (df_tracked['camera'] == target_camera) & 
        (df_tracked['track_id'].astype(str) == str(target_track))
    ]
    
    if target_car.empty:
        print("No records found.")
        return
        
    # Group by the assigned part ID and find their start/end times
    timeline = target_car.groupby('tracked_part_id')['timestamp'].agg(['min', 'max', 'count']).reset_index()
    timeline = timeline.sort_values('min') # Sort chronologically by appearance
    
    for _, row in timeline.iterrows():
        part = row['tracked_part_id']
        start = row['min']
        end = row['max']
        frames = row['count']
        print(f"{part.ljust(10)} | Frames: {str(frames).ljust(4)} | Span: {start} -> {end}")

##Visual Diagnosis

def visualize_tracked_fragment(df_tracked, sync_table, data_root, calib_data, target_camera, target_track, target_part, num_to_display=5, save_dir="runs/check_tracking"):
    """
    Visualizes tracking fragments using a Regex parser to aggressively hunt 
    for timestamps inside messy CSV strings.
    """
    os.makedirs(save_dir, exist_ok=True)
    
    df_filtered = df_tracked[
        (df_tracked['camera'] == target_camera) & 
        (df_tracked['track_id'].astype(str) == str(target_track)) &
        (df_tracked['tracked_part_id'].astype(str) == str(target_part))
    ].sort_values('timestamp')
    
    if df_filtered.empty:
        print(f"❌ No records found for Camera: {target_camera} | Track {target_track}, Part {target_part}")
        return

    print(f"Found {len(df_filtered)} frames for {target_part}. Processing...")
    
    displayed_count = 0
    missing_imgs = 0
    missing_masks = 0
    successful_saves = 0
    sync_failures = 0
    
    for i, (_, row) in enumerate(df_filtered.iterrows()):
        cam = row['camera']
        lidar_ts = row['timestamp']
        mask_path = str(row['mask_path'])
        
        # --- 🚨 THE FIX: REGEX TIMESTAMP HUNTER 🚨 ---
        if cam not in sync_table:
            if sync_failures < 3:
                print(f"🚨 SYNC ERROR: Camera '{cam}' not found as a key in sync_table!")
            sync_failures += 1
            continue
            
        camera_files = sync_table[cam] 
        best_cam_ts = None
        min_diff = float('inf')
        
        for f in camera_files:
            if not f or pd.isna(f):
                continue
                
            # Regex: Find any continuous sequence of 10 or more digits
            match = re.search(r'(\d{10,})', str(f))
            
            if match:
                file_ts_str = match.group(1)
                try:
                    file_ts = int(file_ts_str)
                    diff = abs(file_ts - lidar_ts)
                    if diff < min_diff:
                        min_diff = diff
                        best_cam_ts = file_ts_str
                except ValueError:
                    continue
                
        if best_cam_ts is None:
            if sync_failures < 3:
                # If it still fails, print exactly what the data looks like so we can debug it!
                sample = str(camera_files[:5]) if isinstance(camera_files, list) else "Not a list"
                print(f"🚨 SYNC ERROR: No digits found. Sample list data: {sample}")
            sync_failures += 1
            continue
            
        cam_ts = best_cam_ts
            
        # --- ROBUST IMAGE LOADING ---
        img_path = None
        for ext in ['.jpg', '.png', '.jpeg']:
            possible = os.path.join(data_root, cam, cam_ts + ext)
            if os.path.exists(possible):
                img_path = possible
                break
                
        if not img_path:
            if missing_imgs < 3:
                print(f"🚨 MISSING IMAGE: Looked for {os.path.join(data_root, cam, cam_ts + '.jpg')}")
            missing_imgs += 1
            continue
            
        img = cv2.imread(img_path)
        if img is None:
            continue
            
        undistort_fn = calib_data['cameras'][cam]['undistort_function']
        img_rgb = undistort_fn(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        
        # --- ROBUST MASK LOADING ---
        if not os.path.exists(mask_path):
            if missing_masks < 3:
                print(f"🚨 MISSING MASK: Looked for {mask_path}")
            missing_masks += 1
            continue
            
        try:
            mask = np.load(mask_path)['mask'].astype(bool)
        except Exception as e:
            continue
            
        # --- RENDER OVERLAY ---
        overlay = img_rgb.copy()
        overlay[mask] = [50, 255, 50]  # Bright Green
        img_final = cv2.addWeighted(overlay, 0.5, img_rgb, 0.5, 0)
        
        # --- DISPLAY & SAVE ---
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.imshow(img_final)
        
        info_text = f"Track: {target_track} | {target_part}\nCamera: {cam}\nLidar: {lidar_ts}\nCam TS: {cam_ts}"
        ax.text(15, 40, info_text, color='white', backgroundcolor='black', fontsize=12, weight='bold')
        ax.axis('off')
        
        save_filename = f"track_{target_track}_{target_part}_{lidar_ts}.jpg"
        plt.savefig(os.path.join(save_dir, save_filename), bbox_inches='tight')
        successful_saves += 1
        
        if displayed_count < num_to_display:
            plt.show()
            displayed_count += 1
        else:
            plt.close(fig)

    # --- FINAL REPORT ---
    print("\n" + "="*40)
    print("📋 VISUALIZATION DIAGNOSTIC REPORT")
    print("="*40)
    print(f"Total Frames Processed: {len(df_filtered)}")
    print(f"Successfully Rendered:  {successful_saves}")
    print(f"Sync Failures:          {sync_failures}")
    print(f"Missing Image Files:    {missing_imgs}")
    print(f"Missing Mask Files:     {missing_masks}")
