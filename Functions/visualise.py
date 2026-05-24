import numpy as np
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def visualize_2d_image(df_camera_boxes, target_camera, sync_table, seq_dir, num_samples=5):
    """
    Randomly samples an even spread of frames from the generated DataFrame 
    and overlays the mathematically projected bounding boxes.
    """
    if df_camera_boxes.empty:
        print(f"No bounding boxes found for {target_camera}.")
        return

    # 1. Grab ALL unique timestamps and sort them chronologically
    valid_timestamps = sorted(df_camera_boxes['timestamp'].unique())

    # 2. Force an even spread across the entire sequence
    num_samples = min(num_samples, len(valid_timestamps))
    spaced_indices = np.linspace(0, len(valid_timestamps) - 1, num_samples, dtype=int)
    sample_timestamps = [valid_timestamps[i] for i in spaced_indices]

    # 3. Setup a vertically stacked Matplotlib canvas
    fig, axes = plt.subplots(len(sample_timestamps), 1, figsize=(16, 9 * len(sample_timestamps)), dpi=100)
    if len(sample_timestamps) == 1:
        axes = [axes]

    fig.patch.set_facecolor('#1e1e1e')

    # 4. Loop through the evenly spaced timestamps and plot them
    for ax, ts in zip(axes, sample_timestamps):
        ts_idx = sync_table['timestamp_nanoseconds'].index(ts)
        file_tuple = sync_table[target_camera][ts_idx]
        img_filename = f"{file_tuple[0]}{file_tuple[1]}"
        img_path = os.path.join(seq_dir, target_camera, img_filename)
        
        print(f"Plotting TS: {ts}")
        
        img = plt.imread(img_path)
        ax.imshow(img)
        ax.set_title(f"{target_camera} | Master TS: {ts} | File: {img_filename}", color='white', fontsize=14, pad=10)
        ax.axis('off')

        boxes_in_frame = df_camera_boxes[df_camera_boxes['timestamp'] == ts]

        # 5. Draw the bounding boxes
        for _, row in boxes_in_frame.iterrows():
            # Use the newly added strict boundary columns for drawing
            rect = patches.Rectangle(
                (row['x_min'], row['y_min']), row['width'], row['length'],
                linewidth=2, edgecolor='lime', facecolor='none'
            )
            ax.add_patch(rect)

            label_text = f"{row['object_type']} ({row['track_id']})"
            ax.text(
                row['x_min'], row['y_min'] - 6, label_text,
                color='black', fontsize=9, fontweight='bold',
                bbox=dict(facecolor='lime', edgecolor='none', pad=2.0, alpha=0.8)
            )

    plt.tight_layout()
    plt.show()