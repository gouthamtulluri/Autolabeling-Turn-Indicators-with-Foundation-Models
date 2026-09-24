import os
import ast
import math
import pandas as pd


def _amber_px(indicator_val):
    """
    Parse amber pixel count from left/right_indicator dict-string (model_tools_v18 format).
    Returns 0 if the dict carries 'is_orange_cover': True — those frames must not
    contribute to blinker-ON detection.
    """
    if indicator_val is None:
        return 0
    try:
        if pd.isna(indicator_val):
            return 0
    except (TypeError, ValueError):
        pass
    s = str(indicator_val).strip()
    if s in ('', 'None', 'nan'):
        return 0
    try:
        d = ast.literal_eval(s)
        if d.get('is_orange_cover', False):   # flagged — suppress amber count
            return 0
        pc = d.get('pixel_count', (0, 0))
        return int(pc[1]) if isinstance(pc, (tuple, list)) and len(pc) >= 2 else 0
    except Exception:
        return 0


def _tag_indicator(indicator_val, **tags):
    """Inject key=value tags into an existing indicator dict-string. Returns updated string."""
    s = str(indicator_val).strip() if indicator_val is not None else ''
    if s in ('', 'None', 'nan'):
        return indicator_val          # no mask — nothing to tag
    try:
        d = ast.literal_eval(s)
        d.update(tags)
        return str(d)
    except Exception:
        return indicator_val          # unparseable — leave unchanged


def purge_orange_covers(
    df_master,
    min_amber_pct=70.0,
    min_simultaneous_pct=70.0,
    csv_path="Manual_Annotation.csv"
):
    """
    Detects and flags 'Orange Cover' false-positive vehicles — data is KEPT.

    WHY THIS EXISTS:
      Some vehicles (e.g. construction trucks) have physical orange plastic covers
      on their lights. SAM detects amber on BOTH sides simultaneously across nearly
      every frame — not a blinker signal, just a material property.
      Without flagging, temporal logic would mark both sides as permanently ON.

    HOW IT CLASSIFIES:
      A track is 'Orange Cover' if, across all its frames:
        - left  amber detected in >= min_amber_pct % of frames, AND
        - right amber detected in >= min_amber_pct % of frames, AND
        - both  amber simultaneously in >= min_simultaneous_pct % of frames

    WHAT IT DOES:
      For every row belonging to a flagged track, injects
        'is_orange_cover': True
      into BOTH left_indicator and right_indicator dict-strings.
      _amber_px() respects this flag and returns 0, so apply_temporal_blinker_logic()
      will produce 'ORANGE_COVER' for those frames automatically.
      Rows are NEVER deleted — full audit trail is preserved.

    INPUT:  df_master — df_final_master from process_all_valid_images_with_sam
    OUTPUT: same dataframe with indicator dicts tagged for orange-cover tracks
            (side effect) flagged tracks appended to csv_path
    """
    df = df_master.copy()

    # Compute per-frame amber presence using current (untagged) counts
    df['_l_amber'] = df['left_indicator'].apply(_amber_px) > 0
    df['_r_amber'] = df['right_indicator'].apply(_amber_px) > 0
    df['_both']    = df['_l_amber'] & df['_r_amber']

    # Aggregate per [camera, track_id]
    stats = df.groupby(['camera', 'track_id']).agg(
        start_timestamp           = ('timestamp', 'min'),
        end_timestamp             = ('timestamp', 'max'),
        object_type               = ('object_type', 'first'),
        total_frames              = ('track_id', 'count'),
        left_amber_frames         = ('_l_amber', 'sum'),
        right_amber_frames        = ('_r_amber', 'sum'),
        simultaneous_amber_frames = ('_both', 'sum'),
    ).reset_index()

    stats['left_pct']  = (stats['left_amber_frames']         / stats['total_frames'] * 100).round(2)
    stats['right_pct'] = (stats['right_amber_frames']        / stats['total_frames'] * 100).round(2)
    stats['both_pct']  = (stats['simultaneous_amber_frames'] / stats['total_frames'] * 100).round(2)

    orange = stats[
        (stats['left_pct']  >= min_amber_pct) &
        (stats['right_pct'] >= min_amber_pct) &
        (stats['both_pct']  >= min_simultaneous_pct)
    ]

    df = df.drop(columns=['_l_amber', '_r_amber', '_both'])

    if orange.empty:
        print("✅ No Orange Cover vehicles found. Dataframe unchanged.")
        return df

    flagged_ids = set(orange['track_id'].unique())
    print(f"🏷️  Flagging {len(flagged_ids)} Orange Cover track(s) — rows kept, indicator dicts tagged.")

    # Inject 'is_orange_cover': True into indicator dicts for flagged rows
    flag_mask = df['track_id'].isin(flagged_ids)
    df.loc[flag_mask, 'left_indicator']  = df.loc[flag_mask, 'left_indicator'].apply(
        lambda v: _tag_indicator(v, is_orange_cover=True)
    )
    df.loc[flag_mask, 'right_indicator'] = df.loc[flag_mask, 'right_indicator'].apply(
        lambda v: _tag_indicator(v, is_orange_cover=True)
    )
    print(f"   → Tagged {flag_mask.sum()} rows across all cameras.")

    # Log to CSV for manual review
    log_df = orange[['camera', 'track_id', 'object_type', 'start_timestamp', 'end_timestamp']].copy()
    file_exists = os.path.isfile(csv_path)
    log_df.to_csv(csv_path, mode='a', header=not file_exists, index=False)
    print(f"   ⚠️  Logged {len(log_df)} entries to {csv_path}")

    return df


def apply_temporal_blinker_logic(df_clean, fps, min_orange_pixels=5, min_duration_ms=300):
    """
    Applies temporal physics filtering to determine final blinker state per frame.

    LOGIC:
      A side is ON only when amber pixels are detected in >= N consecutive frames,
      where N = ceil(min_duration_ms / frame_duration_ms).
      This filters out single-frame glints, reflections, and noise.

    INPUT:
      df_tagged  — output of purge_orange_covers() (orange tracks tagged in-place)

    OUTPUT:
      Same dataframe with two new columns added:
        'left_blinker_state'  -> 'ON' | 'OFF' | 'NIL' | 'ORANGE_COVER'
        'right_blinker_state' -> 'ON' | 'OFF' | 'NIL' | 'ORANGE_COVER'

      ON           = amber detected in >= N consecutive frames
      OFF          = amber not detected (or run too short)
      NIL          = SAM found no mask at all for this side this frame
      ORANGE_COVER = frame belongs to a track flagged by purge_orange_covers()
      Original left/right_indicator dict columns are PRESERVED intact.
    """
    ms_per_frame = 1000.0 / fps
    min_consecutive_frames = math.ceil(min_duration_ms / ms_per_frame)
    print(f"⏱️  At {fps} FPS → {min_duration_ms}ms = {min_consecutive_frames} consecutive frames required for ON.")

    df = df_clean.sort_values(by=['camera', 'track_id', 'timestamp']).copy()

    df['_l_px'] = df['left_indicator'].apply(_amber_px)
    df['_r_px'] = df['right_indicator'].apply(_amber_px)
    df['_l_on'] = df['_l_px'] > min_orange_pixels
    df['_r_on'] = df['_r_px'] > min_orange_pixels

    df['left_blinker_state']  = 'OFF'
    df['right_blinker_state'] = 'OFF'

    for (cam, tid), group in df.groupby(['camera', 'track_id']):
        for side, col_raw, col_out in [
            ('left',  '_l_on', 'left_blinker_state'),
            ('right', '_r_on', 'right_blinker_state'),
        ]:
            block_id    = (group[col_raw] != group[col_raw].shift(1)).cumsum()
            block_sizes = group.groupby(block_id)[col_raw].transform('size')
            valid_on    = group[col_raw] & (block_sizes >= min_consecutive_frames)
            df.loc[valid_on.index[valid_on], col_out] = 'ON'

    # NIL: SAM returned no mask at all for this side this frame
    def _nil(col):
        s = col.astype(str).str.strip()
        return col.isna() | s.isin(['None', 'nan', ''])

    df.loc[_nil(df['left_indicator']),  'left_blinker_state']  = 'NIL'
    df.loc[_nil(df['right_indicator']), 'right_blinker_state'] = 'NIL'

    # ORANGE_COVER: overwrite last — these rows are flagged, not real blinker data
    def _is_orange(col):
        def _check(v):
            try:
                return ast.literal_eval(str(v)).get('is_orange_cover', False)
            except Exception:
                return False
        return col.apply(_check)

    df.loc[_is_orange(df['left_indicator']),  'left_blinker_state']  = 'ORANGE_COVER'
    df.loc[_is_orange(df['right_indicator']), 'right_blinker_state'] = 'ORANGE_COVER'

    df = df.drop(columns=['_l_px', '_r_px', '_l_on', '_r_on'])
    return df
