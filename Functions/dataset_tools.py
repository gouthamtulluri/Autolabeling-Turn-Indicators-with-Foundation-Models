import os
import json
import pandas as pd
import numpy as np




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




# ==========================================
# Python function to load raw data into Pandas Dataframe for coding.
# ==========================================

def load_tracks_to_dataframe(annot_path):
    """
    Flattens a track-based JSON into a Pandas DataFrame where each row 
    is a single observation of an object at a specific timestamp.
    """
    with open(annot_path, 'r') as f:
        data = json.load(f)
        
    track_list = data.get('tracks', [])
    if not track_list:
        print("❌ No tracks found to load.")
        return None
        
    print(f"Unrolling {len(track_list)} tracks into a flat DataFrame...")
    
    flat_records = []
    
    for track in track_list:
        track_id = track.get('track_id')
        obj_type = track.get('object_type')
        
        # Grab the arrays
        timestamps = track.get('timestamps', [])
        positions = track.get('positions', [])
        orientations = track.get('orientations', [])
        dimensions = track.get('dimensions', [])
        
        # Loop through time and create a single record for every "tick"
        for i in range(len(timestamps)):
            
            # Safely extract data, handling cases where arrays might be uneven
            pos = positions[i] if i < len(positions) else [np.nan, np.nan, np.nan]
            dim = dimensions[i] if i < len(dimensions) else [np.nan, np.nan, np.nan]
            ori = orientations[i] if i < len(orientations) else np.nan
            
            flat_records.append({
                'track_id': track_id,
                'object_type': obj_type,
                'timestamp': timestamps[i],
                'x': pos[0],
                'y': pos[1],
                'z': pos[2],
                'yaw': ori,
                'length': dim[0],
                'width': dim[1],
                'height': dim[2]
            })
            
    # Convert the list of dictionaries into a Pandas DataFrame
    df = pd.DataFrame(flat_records)
    
    # Sort chronologically, then by track ID for clean reading
    df = df.sort_values(by=['timestamp', 'track_id']).reset_index(drop=True)
    
    print(f"✅ Success! Created DataFrame with {len(df)} total observations.")
    
    return df