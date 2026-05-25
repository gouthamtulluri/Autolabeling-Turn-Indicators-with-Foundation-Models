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

# ==========================================
# Python function to visualise raw data from Driving Dataset
# ==========================================

def explain_data_structure(sequence_root_path):
    """
    Parses the directory and annotations to explain the data structure 
    and label classes.
    """
    print("="*50)
    print("📂 DATASET STRUCTURE EXPLORER")
    print("="*50)
    
    # 1. Show the directory structure
    print(f"Target Sequence: {os.path.basename(sequence_root_path)}")
    print("Available directories/files:")
    
    if not os.path.exists(sequence_root_path):
        print(f"❌ Error: Sequence path '{sequence_root_path}' does not exist.")
        return
        
    for item in sorted(os.listdir(sequence_root_path)):
        print(f"  ├── {item}")
        
    # 2. Parse the annotations file
    annot_path = os.path.join(sequence_root_path, 'annotations.json')
    if not os.path.exists(annot_path):
        print(f"\n❌ Could not find {annot_path}")
        return

    with open(annot_path, 'r') as f:
        data = json.load(f)
        
    print("\n" + "="*50)
    print("📊 ANNOTATION JSON BREAKDOWN (Track-Based)")
    print("="*50)
    
    # Check what keys are at the root level of the JSON
    print(f"Root Keys in JSON: {list(data.keys())}")
    
    # Extract tracks based on specific JSON structure
    track_list = data.get('tracks', []) 
    
    if track_list:
        print(f"\nTotal Individual Objects (Tracks) Annotated: {len(track_list)}")
        print("\nSample Track Structure (First Track - arrays truncated for readability):")
        
        # Make a copy of the first track so we can truncate massive arrays 
        # for a clean display in Jupyter without altering the actual data.
        sample_track = track_list[0].copy()
        
        for massive_key in ['timestamps', 'positions', 'orientations', 'dimensions']:
            if massive_key in sample_track:
                sample_track[massive_key] = f"[{len(sample_track[massive_key])} {massive_key} arrays...]"
        
        # Print the pretty, indented version of the metadata
        print(json.dumps(sample_track, indent=2))
        
        # 3. Extract unique label classes
        print("\n" + "="*50)
        print("🏷️ UNIQUE LABEL CLASSES FOUND")
        print("="*50)
        
        unique_classes = set()
        for track in track_list:
            # Look specifically for 'object_type' key
            obj_class = track.get('object_type', 'Unknown')
            unique_classes.add(obj_class)
                
        if unique_classes:
            for cls in sorted(unique_classes):
                print(f"  - {cls}")
        else:
            print("  - No class labels found inside the tracks.")
    else:
        print("\nCould not find a list of 'tracks' in the JSON.")

# =======================
# LOAD NATIVE SAM3 MODEL 
# =======================      
            
def run_dynamic_sam3_pipeline(
    hf_token,
    data_root="Data",
    output_base_dir="runs/native_sam3_synchronized",
    labels="turn signal, blinker, orange indicator light", 
    conf=0.35,  
    iou=0.7,    
    imgsz=1024, 
    max_frames=50
):
    """
    Dynamically scans a root directory, loads SAM 3.1, and processes multi-camera 
    frames natively with YOLO-style tunable parameters (conf, iou, imgsz).
    """
    os.environ["HF_TOKEN"] = hf_token 

    # ==========================================
    # 1. PARSE LABELS FOR FOUNDATION MODEL
    # ==========================================
    # Convert comma-separated string to the dot-separated format SAM expects
    if isinstance(labels, str):
        label_list = [l.strip() for l in labels.split(',')]
        text_prompt = " . ".join(label_list) + " ."
    elif isinstance(labels, list):
        text_prompt = " . ".join(labels) + " ."
    else:
        text_prompt = labels

    print(f"📝 Formatted Text Prompt: '{text_prompt}'")

    # ==========================================
    # 2. LOAD NATIVE MODEL
    # ==========================================
    torch.cuda.empty_cache()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"🖥️ Using device: {device.upper()}")
    print("🚀 Loading Native Meta SAM 3.1 weights into VRAM...")

    processor = Sam3Processor.from_pretrained("facebook/sam3")
    model = Sam3Model.from_pretrained("facebook/sam3", torch_dtype=torch.float16).to(device)

    # ==========================================
    # 3. DYNAMIC FOLDER DISCOVERY
    # ==========================================
    if not os.path.exists(data_root):
        raise FileNotFoundError(f"❌ Cannot find root data folder: {data_root}")

    run_folders = [f for f in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, f))]

    for run_folder in run_folders:
        print(f"\n" + "="*50)
        print(f"🎬 PROCESSING: {run_folder} | Conf: {conf} | IOU: {iou} | ImgSz: {imgsz}")
        print("="*50)
        
        base_data_dir = os.path.join(data_root, run_folder)
        csv_path = os.path.join(base_data_dir, "timesync_info.csv")
        current_output_dir = os.path.join(output_base_dir, run_folder)
        os.makedirs(current_output_dir, exist_ok=True)
        
        if not os.path.exists(csv_path):
            print(f"⚠️ Skipping '{run_folder}' - Cannot find 'timesync_info.csv'.")
            continue
            
        df = pd.read_csv(csv_path, index_col=0)
        camera_names = [cam for cam in df.index if 'camera' in str(cam)]
        all_frame_columns = [col for col in df.columns if str(col).isdigit()]
        frame_columns = all_frame_columns[:max_frames] if max_frames else all_frame_columns

        # ==========================================
        # 4. THE HIGH-SPEED INFERENCE LOOP
        # ==========================================
        for frame_step in tqdm(frame_columns, desc=f"Processing {run_folder}"):
            
            base_timestamp = str(df.loc["timestamp_nanoseconds", frame_step])
            timestamp_out_dir = os.path.join(current_output_dir, base_timestamp)
            os.makedirs(timestamp_out_dir, exist_ok=True)
            
            for cam in camera_names:
                image_filename = str(df.loc[cam, frame_step])
                img_path = os.path.join(base_data_dir, cam, image_filename)
                
                if not os.path.exists(img_path):
                    continue
                    
                # A. Load & Resize (imgsz mimicry)
                original_image = Image.open(img_path).convert("RGB")
                orig_w, orig_h = original_image.size
                
                # Create a thumbnail for processing to save memory, keeping aspect ratio
                process_image = original_image.copy()
                process_image.thumbnail((imgsz, imgsz), Image.Resampling.LANCZOS)
                
                inputs = processor(images=process_image, text=text_prompt, return_tensors="pt").to(device)
                inputs = {k: v.to(torch.float16) if v.dtype == torch.float32 else v for k, v in inputs.items()}
                
                # B. Inference
                with torch.no_grad():
                    outputs = model(**inputs)
                    
                # C. Post-Process (Apply Conf Threshold & Project back to Original Size)
                results = processor.post_process_instance_segmentation(
                    outputs,
                    threshold=conf,        
                    mask_threshold=0.5,    
                    target_sizes=[(orig_h, orig_w)] # Magic: Upscales masks back to original 4K/1080p size!
                )[0]
                
                masks_tensor = results["masks"]
                scores_tensor = results["scores"]
                
                # D. Custom IOU Filtering (Non-Maximum Suppression)
                # SAM might predict overlapping masks for "blinker" and "turn signal". We filter them here.
                if len(scores_tensor) > 0:
                    boxes = []
                    for m in masks_tensor:
                        y, x = torch.where(m > 0)
                        if len(y) > 0:
                            boxes.append([x.min().float(), y.min().float(), x.max().float(), y.max().float()])
                        else:
                            boxes.append([0.0, 0.0, 0.0, 0.0])
                    
                    boxes_tensor = torch.tensor(boxes).to(device)
                    
                    # Apply NMS using the user's IOU threshold
                    keep_indices = torchvision.ops.nms(boxes_tensor, scores_tensor, iou)
                    
                    final_masks = masks_tensor[keep_indices].cpu().numpy()
                    final_scores = scores_tensor[keep_indices].cpu().numpy()
                else:
                    final_masks = []
                    final_scores = []
                
                # E. Draw Overlays on ORIGINAL High-Res Image
                img_cv2 = cv2.cvtColor(np.array(original_image), cv2.COLOR_RGB2BGR)
                
                if len(final_masks) > 0:
                    for i, mask in enumerate(final_masks):
                        orange_layer = np.zeros_like(img_cv2, dtype=np.uint8)
                        orange_layer[:] = [0, 165, 255] 
                        
                        img_cv2[mask > 0] = cv2.addWeighted(img_cv2[mask > 0], 0.4, orange_layer[mask > 0], 0.6, 0)
                        
                        y_coords, x_coords = np.where(mask > 0)
                        if len(y_coords) > 0 and len(x_coords) > 0:
                            x1, y1 = np.min(x_coords), np.min(y_coords)
                            x2, y2 = np.max(x_coords), np.max(y_coords)
                            cv2.rectangle(img_cv2, (x1, y1), (x2, y2), (0, 0, 255), 2) 
                            
                            # Add the score to the label for debugging
                            score = final_scores[i]
                            cv2.putText(img_cv2, f"Indicator {score:.2f}", (x1, y1-10), 
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
                
                # F. Save Output
                save_path = os.path.join(timestamp_out_dir, f"{cam}.jpg")
                cv2.imwrite(save_path, img_cv2)

    print(f"\n✅ All folders processed successfully! Outputs are neatly organized in: {output_base_dir}")
    return True


