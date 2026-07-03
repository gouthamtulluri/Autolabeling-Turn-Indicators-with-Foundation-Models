import os
import cv2 
import numpy as np
import pandas as pd  
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import torch
import torch.nn.functional as F
import matplotlib.cm as cm
import matplotlib.colors as mcolors

# ==========================================
# 1. 2D NATIVE DETECTION VISUALIZER
# ==========================================
def visualize_2d_image(df_camera_boxes, target_camera, sync_table, seq_dir, num_samples=10, target_track_id=None, target_object_type=None, calib_data=None, apply_undistortion=True):
    """
    Visualizes projected bounding boxes.
    - Filter by target_track_id, target_object_type, or BOTH simultaneously.
    - If neither is provided, randomly samples an even spread of all objects.
    - Optionally applies fisheye undistortion to the images.
    """
    if df_camera_boxes.empty:
        print(f"❌ No bounding boxes found for {target_camera}.")
        return

    # Safety check: We need the calibration file if we want to undistort
    if apply_undistortion and calib_data is None:
        raise ValueError("You must provide 'calib_data' if apply_undistortion is set to True.")

    # Unified Filtering Logic (Handles either, both, or neither!)
    df_target = df_camera_boxes.copy()
    
    if target_track_id is not None:
        df_target = df_target[df_target['track_id'] == target_track_id]
    if target_object_type is not None:
        df_target = df_target[df_target['object_type'] == target_object_type]

    if df_target.empty:
        print(f"❌ No matching boxes found for Track ID: {target_track_id} | Class: {target_object_type}")
        return

    # Determine Timestamps
    valid_timestamps = sorted(df_target['timestamp'].unique())
    num_samples = min(num_samples, len(valid_timestamps))

    if target_track_id is not None:
        # Chronological sampling for specific tracks (how it moves over time)
        sample_timestamps = valid_timestamps[:num_samples]
        print("="*60)
        print(f"🔍 ISOLATING TRACK ID: {target_track_id} " + (f"({target_object_type})" if target_object_type else ""))
        print(f"Showing first {num_samples} chronological frames.")
        print("="*60)
        
    elif target_object_type is not None:
        # Even spread sampling for general classes
        spaced_indices = np.linspace(0, len(valid_timestamps) - 1, num_samples, dtype=int)
        sample_timestamps = [valid_timestamps[i] for i in spaced_indices]
        print("="*60)
        print(f"🔍 ISOLATING OBJECT TYPE: '{target_object_type}'")
        print(f"Showing {num_samples} evenly spaced frames containing this class.")
        print("="*60)
        
    else:
        # Even spread overview
        spaced_indices = np.linspace(0, len(valid_timestamps) - 1, num_samples, dtype=int)
        sample_timestamps = [valid_timestamps[i] for i in spaced_indices]
        print("="*60)
        print(f"🌍 SEQUENCE OVERVIEW (ALL OBJECTS)")
        print(f"Showing {num_samples} evenly spaced frames.")
        print("="*60)

    # Setup a vertically stacked Matplotlib canvas
    fig, axes = plt.subplots(len(sample_timestamps), 1, figsize=(16, 9 * len(sample_timestamps)), dpi=100)
    if len(sample_timestamps) == 1:
        axes = [axes]

    fig.patch.set_facecolor('#1e1e1e')

    # Extract the native undistort function if requested
    if apply_undistortion:
        undistort_function = calib_data['cameras'][target_camera]['undistort_function']

    # Loop through the selected timestamps and plot them
    for ax, ts in zip(axes, sample_timestamps):
        ts_idx = sync_table['timestamp_nanoseconds'].index(ts)
        file_tuple = sync_table[target_camera][ts_idx]
        img_filename = f"{file_tuple[0]}{file_tuple[1]}"
        img_path = os.path.join(seq_dir, target_camera, img_filename)
        
        if not os.path.exists(img_path):
            print(f"⚠️ Image missing: {img_path}")
            continue
            
        # Load image via OpenCV (Native Video Pipeline Standard)
        raw_img = cv2.imread(img_path)
        img_rgb = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
        
        # Apply the flattening math if the flag is True
        if apply_undistortion:
            display_img = undistort_function(img_rgb)
            title_suffix = "(Mathematically Undistorted)"
        else:
            display_img = img_rgb
            title_suffix = "(Raw Fisheye View)"

        ax.imshow(display_img)
        ax.set_title(f"{target_camera} {title_suffix} | Master TS: {ts} | File: {img_filename}", color='white', fontsize=14, pad=10)
        ax.axis('off')

        boxes_in_frame = df_camera_boxes[df_camera_boxes['timestamp'] == ts]

        # Draw the bounding boxes
        for _, row in boxes_in_frame.iterrows():
            
            # The teammate's filtering check 
            if target_track_id is not None and row['track_id'] != target_track_id:
                continue
            if target_object_type is not None and row['object_type'] != target_object_type:
                continue

            # Dynamic styling based on filter
            if target_track_id is not None:
                color, line_weight = 'yellow', 4
            elif target_object_type is not None:
                color, line_weight = 'cyan', 3
            else:
                color, line_weight = 'lime', 2

            rect = patches.Rectangle(
                (row['x_min'], row['y_min']), row['width'], row['length'],
                linewidth=line_weight, edgecolor=color, facecolor='none'
            )
            ax.add_patch(rect)

            label_text = f"{row['object_type']} ({row['track_id']})"
            ax.text(
                row['x_min'], row['y_min'] - 6, label_text,
                color='black', fontsize=10 if line_weight > 2 else 9, fontweight='bold',
                bbox=dict(facecolor=color, edgecolor='none', pad=2.0, alpha=0.9)
            )

    plt.tight_layout()
    plt.show()

# ==========================================
# 2. POST-ASSOCIATION SUCCESS VISUALIZER (DISK READING)
# ==========================================
def visualize_successful_detections(df_results, camera_dataframes, sync_table, data_root, prompt_text, num_images=5, calib_data=None, apply_undistortion=True):
    """
    Merges SAM 3.1 results with original 2D boxes and plots the overlay 
    by dynamically loading the mask arrays from the hard drive.
    """
    if df_results is None or df_results.empty:
        print("❌ No successful results to visualize.")
        return

    if apply_undistortion and calib_data is None:
        raise ValueError("You must provide 'calib_data' if apply_undistortion is set to True.")

    if isinstance(camera_dataframes, dict):
        valid_dfs = []
        for cam, df in camera_dataframes.items():
            if not df.empty:
                df_copy = df.copy()
                if 'camera' not in df_copy.columns:
                    df_copy['camera'] = cam
                valid_dfs.append(df_copy)
        
        if not valid_dfs:
            print("❌ Master bounding box dictionary is empty.")
            return
            
        df_master_boxes = pd.concat(valid_dfs, ignore_index=True)
    else:
        df_master_boxes = camera_dataframes.copy()

    if 'x' in df_master_boxes.columns and 'center_x' not in df_master_boxes.columns:
        df_master_boxes = df_master_boxes.rename(columns={
            'x': 'center_x', 'y': 'center_y', 'width': 'box_width', 'length': 'box_height'
        })

    df_merged = pd.merge(
        df_results, 
        df_master_boxes, 
        on=['camera', 'track_id', 'timestamp', 'object_type'], 
        how='inner'
    )

    if df_merged.empty:
        print("❌ Merge failed. Could not match SAM results back to original boxes.")
        return

    df_sorted = df_merged.sort_values(by='sam_confidence', ascending=False).reset_index(drop=True)
    df_plot = df_sorted.head(num_images)

    print("="*60)
    print(f"🖼️ VISUALIZING TOP {len(df_plot)} '{prompt_text}' DETECTIONS (WITH MASKS)")
    print("="*60)

    for index, row in df_plot.iterrows():
        cam = row['camera']
        master_ts = row['timestamp']
        
        try:
            ts_idx = sync_table['timestamp_nanoseconds'].index(master_ts)
            img_time = int(sync_table[cam][ts_idx][0])
        except (ValueError, IndexError, KeyError):
            continue
            
        score = row['sam_confidence']
        image_path = os.path.join(data_root, cam, f"{img_time}.jpg")
        
        if not os.path.exists(image_path):
            continue

        raw_img = cv2.imread(image_path)
        if raw_img is None:
            continue
            
        img_rgb = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
        
        if apply_undistortion:
            undistort_function = calib_data['cameras'][cam]['undistort_function']
            display_img = undistort_function(img_rgb)
            title_tag = "(Undistorted)"
        else:
            display_img = img_rgb
            title_tag = "(Raw Fisheye)"

        fig, ax = plt.subplots(figsize=(12, 8))
        ax.imshow(display_img)

        # ---> NEW: READ THE MASK FROM DISK ON THE FLY <---
        if 'mask_path' in row and pd.notna(row['mask_path']) and os.path.exists(row['mask_path']):
            # Check if we are loading a compressed .npz archive or an old .npy file
            if str(row['mask_path']).endswith('.npz'):
                # Extract the specific array named 'mask' out of the zip archive
                mask_array = np.load(row['mask_path'])['mask']
            else:
                # Fallback for older, uncompressed files
                mask_array = np.load(row['mask_path'])
            # Create glowing Cyan overlay (R=0, G=1, B=1) at 55% opacity
            color_overlay = np.zeros((mask_array.shape[0], mask_array.shape[1], 4))
            color_overlay[mask_array > 0] = [0, 1, 1, 0.55] 
            ax.imshow(color_overlay)
        # --------------------------------------------------

        cx, cy = row['center_x'], row['center_y']
        w, h = row['box_width'], row['box_height']
        xmin = cx - (w / 2)
        ymin = cy - (h / 2)

        rect = patches.Rectangle(
            (xmin, ymin), w, h, 
            linewidth=3, edgecolor='lime', facecolor='none'
        )
        ax.add_patch(rect)

        label_text = (
            f"{row['object_type']} ({row['track_id']}) {title_tag}\n"
            f"Camera: {cam}\n"
            f"Image TS: {img_time}\n"
            f"Prompt: '{prompt_text}'\n"
            f"Conf: {score:.2f}"
        )
        
        ax.text(
            xmin, ymin - 10, label_text, 
            color='lime', fontsize=11, fontweight='bold',
            bbox=dict(facecolor='black', alpha=0.8, edgecolor='none', pad=3)
        )

        plt.axis('off')
        plt.tight_layout()
        plt.show()
        
# ==========================================
# 3. BATCH COLLAGE MASK STITCHER
# ==========================================
def generate_dynamic_visualizations(
    data_root="Data",
    output_base_root="runs/native_sam3_synchronized",
    vis_base_root="runs/native_sam3_visualizations",
    frames_per_folder=5,
    show_inline_preview=True,
    apply_undistortion=True  # <--- Added parameter
):
    """
    Dynamically scans dataset folders, stitches input/output images side-by-side, 
    and saves the collages into organized visualization directories.
    Optionally undistorts the input images so they match the SAM3 outputs.
    """
    if not os.path.exists(data_root):
        print(f"❌ Error: Cannot find root data folder: {data_root}")
        return False

    run_folders = [f for f in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, f))]
    print(f"📁 Detected {len(run_folders)} dataset folders: {run_folders}")

    for run_folder in run_folders:
        print(f"\n" + "="*50)
        print(f"🎬 GENERATING VISUALS FOR: {run_folder}")
        print("="*50)
        
        base_data_dir = os.path.join(data_root, run_folder)
        output_base_dir = os.path.join(output_base_root, run_folder)
        vis_dir = os.path.join(vis_base_root, run_folder)
        
        os.makedirs(vis_dir, exist_ok=True) 
        csv_path = os.path.join(base_data_dir, "timesync_info.csv")
        
        if not os.path.exists(csv_path):
            print(f"⚠️ Skipping '{run_folder}' - Cannot find 'timesync_info.csv'.")
            continue
            
        df = pd.read_csv(csv_path, index_col=0)
        camera_names = [cam for cam in df.index if 'camera' in str(cam)]
        
        all_frame_columns = [col for col in df.columns if str(col).isdigit()]
        frame_columns = all_frame_columns[:frames_per_folder] if frames_per_folder else all_frame_columns
        
        # --- Dynamically load calibration for this specific folder ---
        calib_data = None
        if apply_undistortion:
            from Functions.common import load_calibration_file
            calib_path = os.path.join(base_data_dir, "calibration.json")
            if os.path.exists(calib_path):
                calib_data = load_calibration_file(calib_path)
            else:
                print(f"⚠️ Missing calibration.json in {run_folder}. Skipping undistortion.")
        # -------------------------------------------------------------

        print(f"🔍 Stitching inspections for {len(frame_columns)} timestamps in {run_folder}...")
        
        for frame_step in frame_columns:
            base_timestamp = str(df.loc["timestamp_nanoseconds", frame_step])
            
            fig, axes = plt.subplots(len(camera_names), 2, figsize=(16, 5 * len(camera_names)))
            fig.suptitle(f"[{run_folder}] Timestamp: {base_timestamp} | Native SAM 3.1", fontsize=24, fontweight='bold')
            
            for idx, cam in enumerate(camera_names):
                image_filename = str(df.loc[cam, frame_step])
                
                input_path = os.path.join(base_data_dir, cam, image_filename)
                output_path = os.path.join(output_base_dir, base_timestamp, f"{cam}.jpg")
                
                # --- LEFT COLUMN: Original Input Image ---
                if os.path.exists(input_path):
                    img_in = cv2.imread(input_path)
                    if img_in is not None:
                        img_in = cv2.cvtColor(img_in, cv2.COLOR_BGR2RGB)
                        
                        # Apply Undistortion to the Input!
                        if apply_undistortion and calib_data:
                            undistort_function = calib_data['cameras'][cam]['undistort_function']
                            img_in = undistort_function(img_in)
                            axes[idx, 0].set_title(f"INPUT: {cam} (Undistorted)", fontsize=16)
                        else:
                            axes[idx, 0].set_title(f"INPUT: {cam} (Raw Fisheye)", fontsize=16)
                            
                        axes[idx, 0].imshow(img_in)
                    else:
                        axes[idx, 0].text(0.5, 0.5, '❌ Corrupt Input Image', ha='center', fontsize=15)
                else:
                    axes[idx, 0].text(0.5, 0.5, '❌ Input Image Not Found', ha='center', fontsize=15)
                    axes[idx, 0].set_title(f"INPUT: {cam}", fontsize=16)
                    
                axes[idx, 0].axis('off') 
                
                # --- RIGHT COLUMN: SAM 3.1 Output Image ---
                # (Since our pipeline fed SAM3 undistorted images, the output is already undistorted)
                if os.path.exists(output_path):
                    img_out = cv2.imread(output_path)
                    if img_out is not None:
                        img_out = cv2.cvtColor(img_out, cv2.COLOR_BGR2RGB)
                        axes[idx, 1].imshow(img_out)
                    else:
                        axes[idx, 1].text(0.5, 0.5, '❌ Corrupt Output Image', ha='center', fontsize=15)
                else:
                    axes[idx, 1].text(0.5, 0.5, '❌ Output Not Generated', ha='center', fontsize=15)
                    
                axes[idx, 1].set_title(f"OUTPUT: {cam} (SAM3 Mask)", fontsize=16)
                axes[idx, 1].axis('off')
                
            plt.tight_layout(rect=[0, 0, 1, 0.98]) 
            
            vis_save_path = os.path.join(vis_dir, f"inspection_{base_timestamp}.jpg")
            plt.savefig(vis_save_path, bbox_inches='tight', dpi=100)
            
            if show_inline_preview and frame_step == frame_columns[0]:
                print(f"📸 Displaying preview for {run_folder} ({base_timestamp}):")
                plt.show()
            else:
                plt.close(fig) 

    print(f"\n✅ All visualizations complete! Organized by dataset in: '{vis_base_root}/'")
    return True
# ==========================================
# 4. TRUE LOGIT HEATMAP VISUALIZER (WITH LEGEND)
# ==========================================
def visualize_true_logit_heatmaps(
    df_results, camera_dataframes, sync_table, data_root, prompt_text, 
    processor, model, device, 
    num_images=5, calib_data=None, apply_undistortion=True
):
    """
    Standalone add-on function that reruns SAM 3.1 on the top detections to extract raw logits.
    Generates a true probability heatmap where color and opacity are driven strictly by the AI's neural certainty.
    Includes a visual colorbar legend.
    """

    if df_results is None or df_results.empty:
        print("❌ No successful results to visualize.")
        return

    if apply_undistortion and calib_data is None:
        raise ValueError("You must provide 'calib_data' if apply_undistortion is set to True.")

    # 1. Flatten the dictionary into a master DataFrame
    if isinstance(camera_dataframes, dict):
        valid_dfs = []
        for cam, df in camera_dataframes.items():
            if not df.empty:
                df_copy = df.copy()
                if 'camera' not in df_copy.columns:
                    df_copy['camera'] = cam
                valid_dfs.append(df_copy)
        
        if not valid_dfs:
            print("❌ Master bounding box dictionary is empty.")
            return
        df_master_boxes = pd.concat(valid_dfs, ignore_index=True)
    else:
        df_master_boxes = camera_dataframes.copy()

    # 2. Map coordinates and merge
    if 'x' in df_master_boxes.columns and 'center_x' not in df_master_boxes.columns:
        df_master_boxes = df_master_boxes.rename(columns={
            'x': 'center_x', 'y': 'center_y', 'width': 'box_width', 'length': 'box_height'
        })

    df_merged = pd.merge(
        df_results, df_master_boxes, 
        on=['camera', 'track_id', 'timestamp', 'object_type'], 
        how='inner'
    )

    if df_merged.empty:
        print("❌ Merge failed. Could not match SAM results back to original boxes.")
        return

    df_sorted = df_merged.sort_values(by='sam_confidence', ascending=False).reset_index(drop=True)
    df_plot = df_sorted.head(num_images)

    print("="*60)
    print(f"🧠 VISUALIZING TOP {len(df_plot)} '{prompt_text}' DETECTIONS (TRUE LOGITS)")
    print("="*60)

    # 3. Drawing Loop
    for index, row in df_plot.iterrows():
        cam = row['camera']
        master_ts = row['timestamp']
        
        try:
            ts_idx = sync_table['timestamp_nanoseconds'].index(master_ts)
            img_time = int(sync_table[cam][ts_idx][0])
        except (ValueError, IndexError, KeyError):
            continue
            
        score = row['sam_confidence']
        image_path = os.path.join(data_root, cam, f"{img_time}.jpg")
        
        if not os.path.exists(image_path):
            continue

        raw_img = cv2.imread(image_path)
        if raw_img is None:
            continue
            
        img_rgb = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
        
        if apply_undistortion:
            undistort_function = calib_data['cameras'][cam]['undistort_function']
            display_img = undistort_function(img_rgb)
            title_tag = "(Undistorted)"
        else:
            display_img = img_rgb
            title_tag = "(Raw Fisheye)"

        # ---> TRUE LOGIT EXTRACTION <---
        pil_image = Image.fromarray(display_img)
        orig_w, orig_h = pil_image.size

        inputs = processor(images=pil_image, text=prompt_text, return_tensors="pt").to(device)
        inputs = {k: v.to(torch.float16) if v.dtype == torch.float32 else v for k, v in inputs.items()}

        with torch.no_grad():
        # Safely auto-cast the model to match the float16 inputs
            device_type = "cuda" if "cuda" in str(device) else "cpu"
            with torch.amp.autocast(device_type=device_type, dtype=torch.float16):
                outputs = model(**inputs)
        # Safely reshape raw logits
        logits = outputs.pred_masks
        logits = logits.view(-1, 1, logits.shape[-2], logits.shape[-1])
        
        # Interpolate the low-res model logits back up to the high-res original image size
        resized_logits = F.interpolate(logits, size=(orig_h, orig_w), mode="bilinear", align_corners=False)
        
        # Convert logits to true 0.0 - 1.0 probabilities using sigmoid
        probabilities = torch.sigmoid(resized_logits).squeeze().cpu().numpy()
        
        if probabilities.ndim == 2:
            probabilities = np.expand_dims(probabilities, axis=0)

        # Find the specific logit map that matches our saved binary mask            
        best_prob_map = None
        if 'mask_path' in row and pd.notna(row['mask_path']) and os.path.exists(row['mask_path']):
            
            # --- NEW .npz SAFE LOADING CODE ---
            mask_path_str = str(row['mask_path'])
            if mask_path_str.endswith('.npz'):
                # Extract the 'mask' array first, THEN cast to boolean
                saved_binary_mask = np.load(mask_path_str)['mask'].astype(bool)
            else:
                # Fallback for old uncompressed files
                saved_binary_mask = np.load(mask_path_str).astype(bool)
            # ----------------------------------
            
            best_iou = 0
            for prob_map in probabilities:
                temp_binary = prob_map > 0.5 
                intersection = np.logical_and(saved_binary_mask, temp_binary).sum()
                union = np.logical_or(saved_binary_mask, temp_binary).sum()
                
                if union > 0:
                    iou = intersection / union
                    if iou > best_iou:
                        best_iou = iou
                        best_prob_map = prob_map
                        
        if best_prob_map is None:
            best_prob_map = probabilities[0] 
        # -------------------------------

        fig, ax = plt.subplots(figsize=(12, 8))
        ax.imshow(display_img)

        # ---> RENDER THE TRUE PROBABILITY HEATMAP <---
        # Map 0.0-1.0 probabilities to a 0-255 grayscale image for OpenCV
        heatmap_gray = (best_prob_map * 255).astype(np.uint8)
        
        # Apply INFERNO colormap (Black -> Purple -> Orange -> Yellow)
        heatmap_color = cv2.applyColorMap(heatmap_gray, cv2.COLORMAP_INFERNO)
        heatmap_color = cv2.cvtColor(heatmap_color, cv2.COLOR_BGR2RGB)
        
        color_overlay = np.zeros((orig_h, orig_w, 4))
        color_overlay[..., :3] = heatmap_color / 255.0 
        
        # Tie the opacity directly to the AI's confidence. 
        alpha_channel = best_prob_map * 0.85 
        
        # Apply a hard cutoff at 10% certainty to keep the background clean
        color_overlay[..., 3] = np.where(best_prob_map > 0.10, alpha_channel, 0)
        
        ax.imshow(color_overlay)
        # ---------------------------------------------

        # Bounding Box Math
        cx, cy = row['center_x'], row['center_y']
        w, h = row['box_width'], row['box_height']
        xmin = cx - (w / 2)
        ymin = cy - (h / 2)

        rect = patches.Rectangle(
            (xmin, ymin), w, h, 
            linewidth=3, edgecolor='lime', facecolor='none'
        )
        ax.add_patch(rect)

        label_text = (
            f"{row['object_type']} ({row['track_id']}) {title_tag}\n"
            f"Camera: {cam}\n"
            f"Image TS: {img_time}\n"
            f"Prompt: '{prompt_text}'\n"
            f"Conf: {score:.2f}"
        )
        
        ax.text(
            xmin, ymin - 10, label_text, 
            color='lime', fontsize=11, fontweight='bold',
            bbox=dict(facecolor='black', alpha=0.8, edgecolor='none', pad=3)
        )

        # ---> DRAW THE COLORBAR LEGEND <---
        norm = mcolors.Normalize(vmin=0.0, vmax=1.0)
        mappable = cm.ScalarMappable(norm=norm, cmap='inferno')
        
        cbar = fig.colorbar(mappable, ax=ax, fraction=0.03, pad=0.04)
        cbar.set_label('SAM 3.1 Pixel Confidence', color='white', fontsize=12, fontweight='bold', labelpad=15)
        
        cbar.ax.yaxis.set_tick_params(color='white', labelcolor='white')
        cbar.outline.set_edgecolor('white')
        # ----------------------------------

        # Make the background of the figure dark to match the dark theme
        fig.patch.set_facecolor('#1e1e1e')
        
        plt.axis('off')
        plt.tight_layout()
        plt.show()