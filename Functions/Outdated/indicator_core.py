import os
import ast
import math
import pandas as pd

def generate_amber_statistics(df_master, min_amber_pct=70.0, min_simultaneous_pct=70.0):     
    """
    Consumes the monolithic df_final_results dataframe.
    Groups by ['camera', 'track_id'] to ensure statistics are isolated per camera angle.
    """
    # Always work on a copy!
    df = df_master.copy()
    
    # 1. Safely extract orange pixels
    def extract_orange(val):
        if isinstance(val, (tuple, list)) and len(val) >= 2: return int(val[1])
        elif isinstance(val, str) and val.startswith('('):
            try: return int(ast.literal_eval(val)[1])
            except: return 0
        return 0 

    df['left_orange'] = df['left_pixel_count'].apply(extract_orange)
    df['right_orange'] = df['right_pixel_count'].apply(extract_orange)
    
    # 2. Boolean logic: Is Amber physically detected in this frame?
    df['left_is_amber'] = df['left_orange'] > 0
    df['right_is_amber'] = df['right_orange'] > 0
    df['both_amber'] = df['left_is_amber'] & df['right_is_amber']
    
    # 3. Group by BOTH Camera and Track ID
    summary = df.groupby(['camera', 'track_id']).agg(
        start_timestamp=('timestamp', 'min'),    
        end_timestamp=('timestamp', 'max'),      
        object_type=('object_type', 'first'),
        total_frames=('track_id', 'count'),           
        left_amber_frames=('left_is_amber', 'sum'),
        right_amber_frames=('right_is_amber', 'sum'),
        simultaneous_amber_frames=('both_amber', 'sum')
    ).reset_index()
    
    # 4. Calculate Percentages 
    summary['left_amber_pct'] = (summary['left_amber_frames'] / summary['total_frames']) * 100.0
    summary['right_amber_pct'] = (summary['right_amber_frames'] / summary['total_frames']) * 100.0
    summary['simultaneous_amber_pct'] = (summary['simultaneous_amber_frames'] / summary['total_frames']) * 100.0
    
    summary['left_amber_pct'] = summary['left_amber_pct'].round(2)
    summary['right_amber_pct'] = summary['right_amber_pct'].round(2)
    summary['simultaneous_amber_pct'] = summary['simultaneous_amber_pct'].round(2)
    
    # 5. Classify Cover
    def classify_cover(row):
        if (row['left_amber_pct'] >= min_amber_pct and 
            row['right_amber_pct'] >= min_amber_pct and 
            row['simultaneous_amber_pct'] >= min_simultaneous_pct):
            return "Orange Cover"
        else:
            return "Red/Clear Cover"
            
    summary['cover_classification'] = summary.apply(classify_cover, axis=1)
    
    final_cols = [
        'camera',
        'track_id', 
        'object_type', 
        'start_timestamp', 
        'end_timestamp',
        'total_frames',
        'left_amber_pct', 
        'right_amber_pct', 
        'simultaneous_amber_pct',
        'cover_classification'
    ]
    
    summary = summary[final_cols].sort_values(['camera', 'start_timestamp']).reset_index(drop=True)
    return summary

def log_manual_annotations(amber_stats_df, cam_name, csv_path="Manual_Annotation.csv"):
    """
    Isolates 'Orange Cover' vehicles and appends them to a master tracking CSV.
    """
    # Isolate only the vehicles classified as Orange Cover
    orange_covers = amber_stats_df[amber_stats_df['cover_classification'] == 'Orange Cover'].copy()
    
    if orange_covers.empty:
        print(f"✅ No Orange Covers found in {cam_name}. Nothing to log.")
        return
        
    # Format the dataframe exactly as requested for the CSV
    orange_covers['camera'] = cam_name
    export_df = orange_covers[['camera', 'track_id', 'start_timestamp', 'end_timestamp']]
    
    # Check if CSV already exists so we only write the header row the very first time
    file_exists = os.path.isfile(csv_path)
    
    # Append the rows to the CSV
    export_df.to_csv(csv_path, mode='a', header=not file_exists, index=False)
    
    print(f"⚠️ Logged {len(export_df)} Orange Cover vehicle(s) from {cam_name} to {csv_path} for manual annotation!")
    
    
# target_cam = "back_right_camera"
main_df = camera_dataframes[target_cam]

# 1. Generate the statistics
amber_stats_df = generate_amber_statistics(main_df, min_amber_pct=70.0, min_simultaneous_pct=70.0)

# 2. Automatically log the difficult cars to the CSV
log_manual_annotations(amber_stats_df, cam_name=target_cam, csv_path=os.path.join(DATA_ROOT, "Manual_Annotation.csv"))

# 3. View the full summary
# display(amber_stats_df)


def log_and_purge_orange_covers(df_master, amber_stats_df, csv_path="Manual_Annotation.csv"):
    """
    Logs 'Orange Cover' vehicles to CSV, then performs a GLOBAL PURGE across all cameras.
    Returns a newly sanitized copy of the master dataframe.
    """
    orange_covers = amber_stats_df[amber_stats_df['cover_classification'] == 'Orange Cover']
    
    if orange_covers.empty:
        print("✅ No Orange Covers found. Returning original dataframe copy.")
        return df_master.copy()
        
    # Dictionary mapping: bad track_id -> object_type
    bad_track_dict = dict(zip(orange_covers['track_id'], orange_covers['object_type']))
    bad_track_ids = list(bad_track_dict.keys())
    
    print(f"🧹 Global Purge: Found {len(bad_track_ids)} Orange Cover vehicle(s) triggering across various cameras.")
    
    csv_rows = []
    
    # Extract the exact camera, start, and end times for logging from the stats dataframe itself!
    for _, row in orange_covers.iterrows():
        csv_rows.append({
            'camera': row['camera'],
            'track_id': row['track_id'],
            'object_type': row['object_type'],
            'start_timestamp': row['start_timestamp'],
            'end_timestamp': row['end_timestamp']
        })
        
    # Safely Purge from the Master Dataframe COPY
    df_clean_master = df_master[~df_master['track_id'].isin(bad_track_ids)].copy()
    df_clean_master = df_clean_master.reset_index(drop=True)
    
    deleted_rows = len(df_master) - len(df_clean_master)
    print(f"   -> Successfully purged {deleted_rows} total rows across all cameras.")
            
    # Save the log to the CSV
    if csv_rows:
        export_df = pd.DataFrame(csv_rows)
        file_exists = os.path.isfile(csv_path)
        export_df.to_csv(csv_path, mode='a', header=not file_exists, index=False)
        print(f"⚠️ Appended {len(export_df)} camera-visibility entries to {csv_path} for manual annotation!")
        
    return df_clean_master


def apply_temporal_blinker_logic(df_clean_master, fps, min_orange_pixels=5, min_duration_ms=300):
    """
    Applies the temporal physics filtering. 
    Groups by ['camera', 'track_id'] so physics are isolated correctly.
    """
    ms_per_frame = 1000.0 / fps
    min_consecutive_frames = math.ceil(min_duration_ms / ms_per_frame)
    
    print(f"⏱️ At {fps} FPS, a {min_duration_ms}ms pulse requires at least {min_consecutive_frames} consecutive frames.")
    
    # Sort dataframe to ensure absolute chronological order per camera per track
    df = df_clean_master.sort_values(by=['camera', 'track_id', 'timestamp']).copy()
    
    def extract_orange(val):
        if isinstance(val, (tuple, list)) and len(val) >= 2: return int(val[1])
        elif isinstance(val, str) and val.startswith('('):
            try: return int(ast.literal_eval(val)[1])
            except: return 0
        return 0 
        
    df['temp_left_or'] = df['left_pixel_count'].apply(extract_orange)
    df['temp_right_or'] = df['right_pixel_count'].apply(extract_orange)
    
    df['raw_left_on'] = df['temp_left_or'] > min_orange_pixels
    df['raw_right_on'] = df['temp_right_or'] > min_orange_pixels
    
    df['Left_indicator'] = "OFF"
    df['Right_indicator'] = "OFF"
    
    # 3. Group by BOTH camera and track_id to process each vehicle's timeline correctly!
    for (cam, track_id), group in df.groupby(['camera', 'track_id']):
        
        for side in ['left', 'right']:
            col_raw = f'raw_{side}_on'
            col_final = f'{side.capitalize()}_indicator'
            
            block_id = (group[col_raw] != group[col_raw].shift(1)).cumsum()
            block_sizes = group.groupby(block_id)[col_raw].transform('size')
            
            valid_on_mask = (group[col_raw] == True) & (block_sizes >= min_consecutive_frames)
            
            # Use the global index of these specific rows to update the master dataframe
            df.loc[valid_on_mask.index[valid_on_mask], col_final] = "ON"
            
    df = df.drop(columns=['temp_left_or', 'temp_right_or', 'raw_left_on', 'raw_right_on'])
    
    # 4. OVERWRITE WITH "NIL": If there was no mask data at all, the status is unknown
    df.loc[df['left_pixel_count'].isna() | (df['left_pixel_count'] == 'None') | (df['left_pixel_count'] == 'NaN'), 'Left_indicator'] = "NIL"
    df.loc[df['right_pixel_count'].isna() | (df['right_pixel_count'] == 'None') | (df['right_pixel_count'] == 'NaN'), 'Right_indicator'] = "NIL"
    
    return df
