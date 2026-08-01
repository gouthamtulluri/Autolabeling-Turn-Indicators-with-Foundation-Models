import os
import sys
import cv2
import torch
import numpy as np
from contextlib import redirect_stdout, redirect_stderr

def get_median_da3_score(mask_array, depth_map):
    """
    Extracts the median DA3 relative depth score ONLY for the pixels
    where the mask is active (mask_array > 0).
    """
    if depth_map is None:
        return float('inf') # Fallback if DA3 failed to load
        
    # Extract only the exact depth pixels that match the SAM mask
    active_depths = depth_map[mask_array > 0]
    
    if len(active_depths) == 0:
        return float('inf')
        
    return float(np.median(active_depths))

def generate_da3_depth_map(flat_img, model_DA3, target_shape):
    """
    Generates the DA3 depth map and resizes it to the target camera shape (H, W).
    """
    import torch
    import cv2
    print("   🧠 Collision detected! Lazy-loading DA3 Relative Depth Map...")
    with torch.no_grad():
        prediction = model_DA3.inference([flat_img])
        if hasattr(prediction, 'depth'):
            raw_depth = prediction.depth[0] if len(prediction.depth.shape) > 2 else prediction.depth
            depth_map = cv2.resize(raw_depth, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_CUBIC)
            return depth_map
    return None