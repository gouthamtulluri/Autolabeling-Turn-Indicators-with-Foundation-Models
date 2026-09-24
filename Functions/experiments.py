"""
experiments.py — Reusable experiment functions for indicator color filter analysis.

Experiments
-----------
    run_max_dist_sweep()   Experiment A2: sweep MAX_DIST with B_MIN fixed.
    run_bmin_sweep()       Experiment A3: sweep B_MIN with MAX_DIST fixed.

    run_mask_threshold_ablation()      Segmentation: sweep SAM3 mask thresholds.
    run_conf_threshold_ablation()      Segmentation: sweep SAM3 confidence thresholds.
    run_single_sam3_inference()        Segmentation: single pass with tuned thresholds.
    visualize_final_dataframe_per_mask() Association: dashboard for 3D mapping and vehicle association.


Typical usage in a notebook cell
---------------------------------
    import sys
    sys.path.insert(0, 'Functions')
    from experiments import run_max_dist_sweep, run_bmin_sweep

    run_max_dist_sweep(
        image_path      = "topic-17-files/.../frame.jpg",
        mask_path       = "topic-17-files/.../frame.npz",
        mask_idx        = 1,
        cam_name        = "front_right_camera",
        calib_data      = calib_data,
        fixed_b_min     = 135,
        max_dist_values = [50, 80, 120],
    )
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.patheffects as pe
from matplotlib.patches import Ellipse, Rectangle
from matplotlib.gridspec import GridSpec


# ─────────────────────────────────────────────────────────────────────────────
# SHARED CONSTANTS  (ideal amber point — do not change)
# ─────────────────────────────────────────────────────────────────────────────
IDEAL_L, IDEAL_A, IDEAL_B = 205, 153, 208
W_L, W_A, W_B             = 1.0, 1.0, 1.0


# ─────────────────────────────────────────────────────────────────────────────
# PRIVATE HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _load_data(image_path, mask_path, mask_idx, cam_name,
               calib_data, expansion_ratio, zoom_pad, context_mult):
    """Load image + mask, undistort, expand vertically, extract pixel arrays."""
    img_bgr = cv2.imread(image_path)
    assert img_bgr is not None, f"Cannot load image: {image_path}"
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    try:
        img_rgb = calib_data['cameras'][cam_name]['undistort_function'](img_rgb)
    except Exception as e:
        print(f"Undistortion skipped: {e}")
    H, W = img_rgb.shape[:2]

    with np.load(mask_path) as data:
        assert str(mask_idx) in data, f"mask_idx={mask_idx} not found in {mask_path}"
        mask_u8 = (data[str(mask_idx)] > 0).astype(np.uint8)

    if expansion_ratio > 0:
        y_idx, _ = np.where(mask_u8 > 0)
        if len(y_idx) > 0:
            k = max(1, int((y_idx.max() - y_idx.min()) * expansion_ratio))
            k = k if k % 2 == 1 else k + 1
            if k >= 3:
                kernel  = cv2.getStructuringElement(cv2.MORPH_RECT, (1, k))
                mask_u8 = cv2.dilate(mask_u8, kernel, iterations=1)

    y_coords, x_coords = np.where(mask_u8 > 0)
    pixels_rgb         = img_rgb[y_coords, x_coords]
    valid              = np.any(pixels_rgb > 0, axis=1)
    y_coords, x_coords, pixels_rgb = y_coords[valid], x_coords[valid], pixels_rgb[valid]
    assert len(pixels_rgb) > 0, "No non-black pixels inside the mask."

    lab                    = cv2.cvtColor(
                                 pixels_rgb.reshape(-1, 1, 3).astype(np.uint8),
                                 cv2.COLOR_RGB2LAB
                             ).reshape(-1, 3).astype(float)
    L_vals, A_vals, B_vals = lab[:, 0], lab[:, 1], lab[:, 2]
    scatter_rgb            = pixels_rgb / 255.0

    x0 = max(0, x_coords.min() - zoom_pad);  x1 = min(W, x_coords.max() + zoom_pad)
    y0 = max(0, y_coords.min() - zoom_pad);  y1 = min(H, y_coords.max() + zoom_pad)
    cx_local = x_coords - x0;  cy_local = y_coords - y0
    crop_h, crop_w = y1 - y0, x1 - x0

    ctx = int(max(crop_w, crop_h) * context_mult)
    zx0, zx1 = max(0, x0 - ctx), min(W, x1 + ctx)
    zy0, zy1 = max(0, y0 - ctx), min(H, y1 + ctx)

    return (img_rgb, pixels_rgb, L_vals, A_vals, B_vals, scatter_rgb,
            x0, y0, x1, y1, cx_local, cy_local, crop_h, crop_w,
            zx0, zy0, zx1, zy1)


def _classify(L_vals, A_vals, B_vals, max_dist, b_min):
    """Split pixels into: amber accepted / fail B_MIN floor / fail distance."""
    dist      = np.sqrt(W_L*(L_vals-IDEAL_L)**2 +
                        W_A*(A_vals-IDEAL_A)**2 +
                        W_B*(B_vals-IDEAL_B)**2)
    pass_b    = (B_vals >= b_min) if b_min > 0 else np.ones(len(B_vals), dtype=bool)
    pass_dist = dist < max_dist
    return pass_b & pass_dist, ~pass_b, pass_b & ~pass_dist


def _render_lab_bg(max_dist, b_min, mode):
    """
    Render a 256x256 CIELAB color-space swatch:
      accepted region -> true color,  rejected region -> darkened (x0.25).

    mode='lb'  X = b*, Y = L*   (fix A = IDEAL_A)
    mode='ab'  X = a*, Y = b*   (fix L = IDEAL_L)
    """
    arr    = np.arange(256)
    Xa, Ya = np.meshgrid(arr, arr)      # [row=y, col=x]

    L_g, A_g, B_g = (Ya, np.full_like(Xa, IDEAL_A), Xa) if mode == 'lb' \
                    else (np.full_like(Xa, IDEAL_L), Xa, Ya)

    rgb_img  = cv2.cvtColor(np.dstack((L_g, A_g, B_g)).astype(np.uint8),
                            cv2.COLOR_LAB2RGB)
    dist_bg  = np.sqrt(W_L*(L_g-IDEAL_L)**2 + W_A*(A_g-IDEAL_A)**2 + W_B*(B_g-IDEAL_B)**2)
    b_ok     = (B_g >= b_min) if b_min > 0 else np.ones_like(B_g, dtype=bool)
    accepted = (dist_bg <= max_dist) & b_ok
    dark     = (rgb_img.astype(float) * 0.25).astype(np.uint8)
    return np.where(np.expand_dims(accepted, 2), rgb_img, dark)


def _draw_full_image_panel(ax, img_rgb, zy0, zy1, zx0, zx1,
                            x0, y0, x1, crop_w, crop_h,
                            mask_idx, cam_name, fixed_label, txt):
    ax.imshow(img_rgb[zy0:zy1, zx0:zx1])
    ax.axis('off')
    ax.set_title(
        f"Indicator Region  |  {cam_name}  |  Mask {mask_idx}  |  {fixed_label}",
        color=txt, fontsize=13, fontweight='bold', pad=6)
    ax.add_patch(mpatches.FancyBboxPatch(
        (x0-zx0, y0-zy0), crop_w, crop_h, boxstyle='square,pad=0',
        linewidth=2.5, edgecolor='#cc0000', facecolor='none'))
    cx = (x0-zx0 + x1-zx0) / 2
    ax.annotate(f"Mask {mask_idx}", xy=(cx, y0-zy0),
                xytext=(cx, max(2, y0-zy0 - (zy1-zy0)*0.07)),
                color='#cc0000', fontsize=11, fontweight='bold', ha='center',
                arrowprops=dict(arrowstyle='->', color='#cc0000', lw=1.8))


def _draw_cutout_panel(ax, img_rgb, y0, y1, x0, x1,
                        cy_local, cx_local, crop_h, crop_w,
                        amber, fail_bmin, fail_dist, row_label, txt):
    ax.set_facecolor('white')
    crop_base = img_rgb[y0:y1, x0:x1].copy()
    dimmed    = (crop_base.astype(float) * 0.25).astype(np.uint8)
    overlay   = np.zeros((crop_h, crop_w, 3), dtype=np.uint8)
    overlay[cy_local[amber],     cx_local[amber]]     = [0,   210,  80]
    overlay[cy_local[fail_bmin], cx_local[fail_bmin]] = [30,  120, 255]
    overlay[cy_local[fail_dist], cx_local[fail_dist]] = [230,  50,  50]
    active  = amber | fail_bmin | fail_dist
    display = dimmed.copy()
    display[cy_local[active], cx_local[active]] = cv2.addWeighted(
        crop_base[cy_local[active], cx_local[active]], 0.25,
        overlay[cy_local[active],   cx_local[active]], 0.75, 0)
    ax.imshow(display);  ax.axis('off')
    ax.set_title(row_label, color=txt, fontsize=9, pad=5)
    ax.legend(handles=[
        mpatches.Patch(color='#00d250', label=f'Amber accepted  ({amber.sum()} px)'),
        mpatches.Patch(color='#1e78ff', label=f'Fail B_MIN floor  ({fail_bmin.sum()} px)'),
        mpatches.Patch(color='#e63232', label=f'Fail distance  ({fail_dist.sum()} px)'),
    ], loc='lower left', fontsize=8,
       facecolor='white', labelcolor=txt, framealpha=0.9, edgecolor='#ccc')
    for sp in ax.spines.values(): sp.set_edgecolor('#ccc')


def _draw_color_ax(ax, mode, bg_img, scatter_x, scatter_y, scatter_rgb,
                   b_min, semi_x, semi_y, txt):
    """Render one CIELAB color-space axes (L* vs b* or a* vs b*)."""
    ax.set_facecolor('#f0f0f0')
    ax.imshow(bg_img, extent=[0,255,0,255], origin='lower', aspect='auto', alpha=0.95)

    cx = IDEAL_B if mode == 'lb' else IDEAL_A
    cy = IDEAL_L if mode == 'lb' else IDEAL_B
    ax.add_patch(Ellipse(
        (cx, cy), width=2*semi_x, height=2*semi_y,
        fill=False, edgecolor='white', linewidth=2.5, linestyle='--',
        path_effects=[pe.withStroke(linewidth=4, foreground='black')]))
    ax.plot(cx, cy, 'w+', markersize=16, markeredgewidth=3,
            path_effects=[pe.withStroke(linewidth=4, foreground='black')])

    if b_min > 0:
        if mode == 'lb':
            ax.axvline(b_min, color='#00aaff', lw=2.5)
            ax.add_patch(Rectangle((0,0), b_min, 255,
                                   fill=True, color='black', alpha=0.25, hatch='//'))
        else:
            ax.axhline(b_min, color='#00aaff', lw=2.5)
            ax.add_patch(Rectangle((0,0), 255, b_min,
                                   fill=True, color='black', alpha=0.25, hatch='//'))
    else:
        ax.text(10, 230, 'B_MIN disabled', color='#00aaff', fontsize=9, fontweight='bold')

    ax.scatter(scatter_x, scatter_y, c=scatter_rgb, s=8, alpha=0.8, linewidths=0, zorder=5)

    if mode == 'lb':
        xlabel, ylabel, title = 'b*  (Blue <- -> Yellow)', 'L*  (Dark <- -> Bright)', 'L* vs b*'
    else:
        xlabel, ylabel, title = 'a*  (Green <- -> Red)', 'b*  (Blue <- -> Yellow)', 'a* vs b*'

    ax.set_xlim(0, 255);  ax.set_ylim(0, 255)
    ax.set_xlabel(xlabel, color=txt, fontsize=10, fontweight='bold')
    ax.set_ylabel(ylabel, color=txt, fontsize=10, fontweight='bold')
    ax.set_title(title, color=txt, fontsize=11, pad=5)
    ax.tick_params(colors=txt, labelsize=8)
    for sp in ax.spines.values(): sp.set_edgecolor('#aaa'); sp.set_linewidth(1.5)


# ─────────────────────────────────────────────────────────────────────────────
# PUBLIC FUNCTIONS
# ─────────────────────────────────────────────────────────────────────────────

# =============================================================================
# BLINKING EXPERIMENTS (Color & Frequency Filters)
# =============================================================================

def run_max_dist_sweep(
    image_path,
    mask_path,
    mask_idx,
    cam_name,
    calib_data,
    fixed_b_min     = 135,
    max_dist_values = (50, 80, 120),
    expansion_ratio = 0.20,
    zoom_pad        = 20,
    context_mult    = 2.5,
):
    """
    Experiment A2 — MAX_DIST sweep (B_MIN fixed).

    One row per MAX_DIST value, 3 columns per row:
      Col 0 : indicator cutout  (green=amber, blue=fail B_MIN, red=fail distance)
      Col 1 : L* vs b* CIELAB plane with acceptance boundary + pixel scatter
      Col 2 : a* vs b* CIELAB plane with acceptance boundary + pixel scatter

    Parameters
    ----------
    image_path       : str   path to the camera image
    mask_path        : str   path to the NPZ mask file
    mask_idx         : int   key inside the NPZ (e.g. 1)
    cam_name         : str   camera name for undistort_function lookup
    calib_data       : dict  calibration dict with undistort functions
    fixed_b_min      : int   B* floor held constant (default 135)
    max_dist_values  : list  3 ellipsoid radii to sweep (default [50, 80, 120])
    expansion_ratio  : float vertical mask dilation (0 = exact SAM mask)
    zoom_pad         : int   pixel padding around tight mask crop
    context_mult     : float context window size relative to mask bounding box
    """
    TXT = '#111111'
    (img_rgb, pixels_rgb, L_vals, A_vals, B_vals, scatter_rgb,
     x0, y0, x1, y1, cx_local, cy_local, crop_h, crop_w,
     zx0, zy0, zx1, zy1) = _load_data(
         image_path, mask_path, mask_idx, cam_name,
         calib_data, expansion_ratio, zoom_pad, context_mult)

    N   = len(max_dist_values)
    fig = plt.figure(figsize=(20, 5 + 5.5*N), facecolor='white')
    gs  = GridSpec(N+1, 3, figure=fig, height_ratios=[1.8]+[1]*N,
                   hspace=0.30, wspace=0.18, top=0.94, bottom=0.04,
                   left=0.04, right=0.97)

    _draw_full_image_panel(
        fig.add_subplot(gs[0, :]), img_rgb, zy0, zy1, zx0, zx1,
        x0, y0, x1, crop_w, crop_h, mask_idx, cam_name,
        f"B_MIN fixed = {fixed_b_min}", TXT)

    for i, max_dist in enumerate(max_dist_values):
        amber, fail_bmin, fail_dist = _classify(L_vals, A_vals, B_vals, max_dist, fixed_b_min)
        n_amber   = int(amber.sum())
        n_total   = len(pixels_rgb)
        amber_pct = n_amber / n_total * 100
        label = (f"MAX_DIST = {max_dist}  |  "
                 f"amber_pct = {amber_pct:.1f}%  ({n_amber} / {n_total} px)")

        _draw_cutout_panel(fig.add_subplot(gs[i+1, 0]), img_rgb, y0, y1, x0, x1,
                            cy_local, cx_local, crop_h, crop_w,
                            amber, fail_bmin, fail_dist, label, TXT)
        _draw_color_ax(fig.add_subplot(gs[i+1, 1]), 'lb',
                       _render_lab_bg(max_dist, fixed_b_min, 'lb'),
                       B_vals, L_vals, scatter_rgb, fixed_b_min,
                       max_dist/np.sqrt(W_B), max_dist/np.sqrt(W_L), TXT)
        _draw_color_ax(fig.add_subplot(gs[i+1, 2]), 'ab',
                       _render_lab_bg(max_dist, fixed_b_min, 'ab'),
                       A_vals, B_vals, scatter_rgb, fixed_b_min,
                       max_dist/np.sqrt(W_A), max_dist/np.sqrt(W_B), TXT)

    fig.suptitle(
        f"Experiment A2 — MAX_DIST Sweep  |  B_MIN fixed = {fixed_b_min}  "
        f"|  Ideal = (L={IDEAL_L}, a={IDEAL_A}, b={IDEAL_B})",
        color=TXT, fontsize=13, fontweight='bold')
    plt.show()


def run_bmin_sweep(
    image_path,
    mask_path,
    mask_idx,
    cam_name,
    calib_data,
    fixed_max_dist  = 80,
    b_min_values    = (0, 150, 190),
    expansion_ratio = 0.20,
    zoom_pad        = 20,
    context_mult    = 2.5,
):
    """
    Experiment A3 — B_MIN sweep (MAX_DIST fixed).

    One row per B_MIN value, 3 columns per row:
      Col 0 : indicator cutout  (green=amber, blue=fail B_MIN, red=fail distance)
      Col 1 : L* vs b* CIELAB plane with acceptance boundary + pixel scatter
      Col 2 : a* vs b* CIELAB plane with acceptance boundary + pixel scatter

    Parameters
    ----------
    image_path       : str   path to the camera image
    mask_path        : str   path to the NPZ mask file
    mask_idx         : int   key inside the NPZ (e.g. 1)
    cam_name         : str   camera name for undistort_function lookup
    calib_data       : dict  calibration dict with undistort functions
    fixed_max_dist   : int   ellipsoid radius held constant (default 80)
    b_min_values     : list  3 B* floor values to sweep (0 = disabled)
    expansion_ratio  : float vertical mask dilation (0 = exact SAM mask)
    zoom_pad         : int   pixel padding around tight mask crop
    context_mult     : float context window size relative to mask bounding box
    """
    TXT = '#111111'
    (img_rgb, pixels_rgb, L_vals, A_vals, B_vals, scatter_rgb,
     x0, y0, x1, y1, cx_local, cy_local, crop_h, crop_w,
     zx0, zy0, zx1, zy1) = _load_data(
         image_path, mask_path, mask_idx, cam_name,
         calib_data, expansion_ratio, zoom_pad, context_mult)

    semi = {
        'lb_x': fixed_max_dist/np.sqrt(W_B), 'lb_y': fixed_max_dist/np.sqrt(W_L),
        'ab_x': fixed_max_dist/np.sqrt(W_A), 'ab_y': fixed_max_dist/np.sqrt(W_B),
    }

    N   = len(b_min_values)
    fig = plt.figure(figsize=(20, 5 + 5.5*N), facecolor='white')
    gs  = GridSpec(N+1, 3, figure=fig, height_ratios=[1.8]+[1]*N,
                   hspace=0.30, wspace=0.18, top=0.94, bottom=0.04,
                   left=0.04, right=0.97)

    _draw_full_image_panel(
        fig.add_subplot(gs[0, :]), img_rgb, zy0, zy1, zx0, zx1,
        x0, y0, x1, crop_w, crop_h, mask_idx, cam_name,
        f"MAX_DIST fixed = {fixed_max_dist}", TXT)

    for i, b_min in enumerate(b_min_values):
        amber, fail_bmin, fail_dist = _classify(L_vals, A_vals, B_vals, fixed_max_dist, b_min)
        n_amber   = int(amber.sum())
        n_total   = len(pixels_rgb)
        amber_pct = n_amber / n_total * 100
        bmin_str  = f"B_MIN = {b_min}" if b_min > 0 else "B_MIN = disabled"
        label = (f"{bmin_str}  |  "
                 f"amber_pct = {amber_pct:.1f}%  ({n_amber} / {n_total} px)")

        _draw_cutout_panel(fig.add_subplot(gs[i+1, 0]), img_rgb, y0, y1, x0, x1,
                            cy_local, cx_local, crop_h, crop_w,
                            amber, fail_bmin, fail_dist, label, TXT)
        _draw_color_ax(fig.add_subplot(gs[i+1, 1]), 'lb',
                       _render_lab_bg(fixed_max_dist, b_min, 'lb'),
                       B_vals, L_vals, scatter_rgb, b_min,
                       semi['lb_x'], semi['lb_y'], TXT)
        _draw_color_ax(fig.add_subplot(gs[i+1, 2]), 'ab',
                       _render_lab_bg(fixed_max_dist, b_min, 'ab'),
                       A_vals, B_vals, scatter_rgb, b_min,
                       semi['ab_x'], semi['ab_y'], TXT)

    fig.suptitle(
        f"Experiment A3 — B_MIN Sweep  |  MAX_DIST fixed = {fixed_max_dist}  "
        f"|  Ideal = (L={IDEAL_L}, a={IDEAL_A}, b={IDEAL_B})",
        color=TXT, fontsize=13, fontweight='bold')
    plt.show()

import ast
import pandas as pd
import matplotlib.patches as patches

# =============================================================================
# ASSOCIATION EXPERIMENTS (Tracking & Depth Matching)
# =============================================================================

def visualize_final_dataframe_per_mask(df_frame, image_path, calib_data):
    raw_img = cv2.imread(image_path)
    if raw_img is None:
        print(f"❌ Error: Could not load image at {image_path}")
        return

    img_rgb = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
    cam_name = df_frame['camera'].iloc[0]
    undistort_function = calib_data['cameras'][cam_name]['undistort_function']
    flat_img = undistort_function(img_rgb)
    img_h, img_w = flat_img.shape[:2]

    masks_dict = {}

    # ── Pass 1: seed centroids from associated_masks ──────────────────────
    for _, row in df_frame.iterrows():
        assoc_str = row.get('associated_masks', '[]')
        if pd.isna(assoc_str):
            continue
        try:
            cands = ast.literal_eval(str(assoc_str))
            for cand in cands:
                m_idx = cand.get('mask_idx')
                if m_idx is not None and m_idx not in masks_dict:
                    masks_dict[m_idx] = {
                        'mask_idx':    m_idx,
                        'cx':          cand.get('cx'),
                        'cy':          cand.get('cy'),
                        'cx_3d':       cand.get('cx_3d'),
                        'cy_3d':       cand.get('cy_3d'),
                        'state_tag':   cand.get('state_tag', -1),
                        'candidates':  [],
                        'winner':      None,
                        'winner_side': None,
                    }
        except Exception:
            pass

    # ── Pass 2: assign winners + always capture 3D from indicator cols ──────
    for _, row in df_frame.iterrows():
        for side, col in [
            ('REAR_LEFT',   'rear_left_indicator'),
            ('REAR_RIGHT',  'rear_right_indicator'),
            ('FRONT_LEFT',  'front_left_indicator'),
            ('FRONT_RIGHT', 'front_right_indicator'),
        ]:
            raw_val = row.get(col, None)
            if raw_val is None or (isinstance(raw_val, float) and pd.isna(raw_val)):
                continue
            raw_str = str(raw_val).strip()
            if raw_str in ('None', 'nan', ''):
                continue
            try:
                ind = ast.literal_eval(raw_str)
                m_idx = ind.get('mask_idx')
                if m_idx is None:
                    continue

                # Seed if not present
                if m_idx not in masks_dict:
                    masks_dict[m_idx] = {
                        'mask_idx':    m_idx,
                        'cx':          ind.get('mask_cx'),
                        'cy':          ind.get('mask_cy'),
                        'cx_3d':       ind.get('cx_3d'),
                        'cy_3d':       ind.get('cy_3d'),
                        'state_tag':   ind.get('state_tag', -1),
                        'candidates':  [],
                        'winner':      None,
                        'winner_side': None,
                    }

                m = masks_dict[m_idx]
                # Always overwrite 3D coords from indicator — they are the most precise
                if ind.get('cx_3d') is not None:  m['cx_3d'] = ind.get('cx_3d')
                if ind.get('cy_3d') is not None:  m['cy_3d'] = ind.get('cy_3d')
                if m['cx'] is None:               m['cx']    = ind.get('mask_cx')
                if m['cy'] is None:               m['cy']    = ind.get('mask_cy')
                # state_tag: keep the best (1 > 0 > -1)
                if ind.get('state_tag', -1) > m['state_tag']:
                    m['state_tag'] = ind.get('state_tag', -1)

                m['winner']      = row
                m['winner_side'] = side

            except Exception:
                pass

    # STRICT DYNAMIC CANDIDATE BACKTRACKING
    for m_idx, m_data in masks_dict.items():
        m_cx, m_cy = m_data['cx'], m_data['cy']
        if m_cx is None or m_cy is None:
            continue

        for _, row in df_frame.iterrows():
            car_pts = []
            for c_col in ['front_corners_2d', 'rear_corners_2d']:
                c_str = row.get(c_col, None)
                if type(c_str) is float or c_str is None:
                    continue
                try:
                    pts = (np.array(ast.literal_eval(c_str))
                           if isinstance(c_str, str) else np.array(c_str))
                    if len(pts) > 0:
                        car_pts.extend(pts)
                except Exception:
                    pass

            if not car_pts:
                continue

            car_pts = np.array(car_pts)
            x_min, y_min = np.min(car_pts, axis=0)
            x_max, y_max = np.max(car_pts, axis=0)

            if x_min <= m_cx <= x_max and y_min <= m_cy <= y_max:
                already = any(int(c['track_id']) == int(row['track_id'])
                              for c in m_data['candidates'])
                if not already:
                    m_data['candidates'].append(row)

    # PLOT DASHBOARD PER MASK
    for m_idx, m_data in masks_dict.items():
        m_cx, m_cy = m_data['cx'], m_data['cy']

        all_pts    = []
        cand_boxes = []

        for cand_row in m_data['candidates']:
            c_track_id = int(cand_row['track_id'])
            cand_pts   = []

            for c_col in ['front_corners_2d', 'rear_corners_2d']:
                c_str = cand_row.get(c_col, None)
                if type(c_str) is float or c_str is None:
                    continue
                try:
                    pts = (np.array(ast.literal_eval(c_str))
                           if isinstance(c_str, str) else np.array(c_str))
                    if len(pts) > 0:
                        pts[:, 0] = np.clip(pts[:, 0], 0, img_w - 1)
                        pts[:, 1] = np.clip(pts[:, 1], 0, img_h - 1)
                        cand_pts.extend(pts)
                        all_pts.extend(pts)
                except Exception:
                    pass

            if cand_pts:
                cand_pts = np.array(cand_pts)
                c_xmin, c_ymin = np.min(cand_pts, axis=0).astype(int)
                c_xmax, c_ymax = np.max(cand_pts, axis=0).astype(int)
                cand_boxes.append({
                    'track_id': c_track_id, 'row': cand_row,
                    'xmin': c_xmin, 'ymin': c_ymin,
                    'xmax': c_xmax, 'ymax': c_ymax,
                })

        if not cand_boxes:
            continue

        all_pts = np.array(all_pts)
        x_min, y_min = np.min(all_pts, axis=0).astype(int)
        x_max, y_max = np.max(all_pts, axis=0).astype(int)

        if m_cx is not None:
            x_min, x_max = min(x_min, int(m_cx)), max(x_max, int(m_cx))
        if m_cy is not None:
            y_min, y_max = min(y_min, int(m_cy)), max(y_max, int(m_cy))

        pad = 80
        x1 = max(0,     x_min - pad);  y1 = max(0,     y_min - pad)
        x2 = min(img_w, x_max + pad);  y2 = min(img_h, y_max + pad)

        crop_img = flat_img[y1:y2, x1:x2]
        if crop_img.size == 0:
            continue

        winner = m_data['winner']
        cx3d      = m_data['cx_3d']
        cy3d      = m_data['cy_3d']
        state_tag = m_data['state_tag']

        # depth from mask 3D centroid if available, else from winner vehicle position
        if cx3d is not None and cy3d is not None and pd.notna(cx3d) and pd.notna(cy3d):
            depth_val   = np.sqrt(float(cx3d)**2 + float(cy3d)**2)
            tag_str     = "(3D Success)" if state_tag == 1 else "(2D Fallback)"
            plot_cx3d   = float(cx3d)
            plot_cy3d   = float(cy3d)
        elif winner is not None and pd.notna(winner.get('x_3d')) and pd.notna(winner.get('y_3d')):
            plot_cx3d   = float(winner['x_3d'])
            plot_cy3d   = float(winner['y_3d'])
            depth_val   = np.sqrt(plot_cx3d**2 + plot_cy3d**2)
            tag_str     = "(Approx — vehicle centre)"
        else:
            plot_cx3d   = None
            plot_cy3d   = None
            depth_val   = 0.0
            tag_str     = "(No 3D data)"

        fig, (ax_cand, ax_fin, ax_bev) = plt.subplots(1, 3, figsize=(24, 6))
        fig.suptitle(
            f"Mask ID: {m_idx}  |  "
            f"STRICT Contained By {len(cand_boxes)} Vehicles  |  "
            f"Est. Mask Depth: {depth_val:.1f} m",
            fontweight='bold', fontsize=16
        )

        # ── Panel 1: Candidates ───────────────────────────────────────────
        ax_cand.imshow(crop_img)
        ax_cand.set_title(f"Target Candidates ({len(cand_boxes)})", fontsize=12)
        ax_cand.axis('off')

        for box in cand_boxes:
            bw = box['xmax'] - box['xmin']
            bh = box['ymax'] - box['ymin']
            rect = patches.Rectangle(
                (box['xmin'] - x1, box['ymin'] - y1), bw, bh,
                linewidth=2, edgecolor='cyan', facecolor='none', linestyle='dashed')
            ax_cand.add_patch(rect)
            ax_cand.text(
                box['xmin'] - x1, max(0, box['ymin'] - y1 - 10),
                f"Target ID: {box['track_id']}",
                color='cyan', weight='bold',
                bbox=dict(facecolor='black', alpha=0.6, edgecolor='none'))

        if m_cx is not None and m_cy is not None:
            mcx_crop, mcy_crop = m_cx - x1, m_cy - y1
            ax_cand.plot(mcx_crop, mcy_crop, 'w+', markersize=14, markeredgewidth=3)
            ax_cand.text(
                mcx_crop + 10, mcy_crop, f"Mask {m_idx}", color='white', weight='bold',
                bbox=dict(facecolor='black', alpha=0.6, edgecolor='none', pad=2))

        # ── Panel 2: Final Winner ─────────────────────────────────────────
        ax_fin.imshow(crop_img)
        ax_fin.set_title("Final Associated Vehicle", fontsize=12)
        ax_fin.axis('off')

        if winner is not None:
            w_tid = int(winner['track_id'])
            w_box = next((b for b in cand_boxes if b['track_id'] == w_tid), None)

            if w_box:
                bw = w_box['xmax'] - w_box['xmin']
                bh = w_box['ymax'] - w_box['ymin']
                rect = patches.Rectangle(
                    (w_box['xmin'] - x1, w_box['ymin'] - y1), bw, bh,
                    linewidth=3, edgecolor='#00FF00', facecolor='none')
                ax_fin.add_patch(rect)
                ax_fin.text(
                    w_box['xmin'] - x1, max(0, w_box['ymin'] - y1 - 10),
                    f"WINNER ID: {w_tid}",
                    color='#00FF00', weight='bold',
                    bbox=dict(facecolor='black', alpha=0.6, edgecolor='none'))

            # Color by side
            m_color = 'red'
            if m_data['winner_side'] is not None:
                side = m_data['winner_side']
                if 'LEFT' in side:   m_color = 'gold'
                elif 'RIGHT' in side: m_color = 'orange'

            if m_cx is not None and m_cy is not None:
                mcx_crop, mcy_crop = m_cx - x1, m_cy - y1
                ax_fin.plot(mcx_crop, mcy_crop,
                            marker='*', color=m_color,
                            markersize=18, markeredgecolor='black')
                ax_fin.text(
                    mcx_crop + 15, mcy_crop,
                    f"{m_data['winner_side']} INDICATOR",
                    color=m_color, weight='bold',
                    bbox=dict(facecolor='black', alpha=0.7, edgecolor='none'))
        else:
            ax_fin.text(0.5, 0.5, "NO WINNER",
                        color='red', fontsize=20, weight='bold',
                        ha='center', va='center', transform=ax_fin.transAxes)
            if m_cx is not None and m_cy is not None:
                ax_fin.plot(m_cx - x1, m_cy - y1, 'rX', markersize=14)

        # ── Panel 3: BEV ─────────────────────────────────────────────────
        ax_bev.set_title("3D Bird's Eye View (X-Y Plane)", fontsize=12)
        ax_bev.grid(True, linestyle='--', alpha=0.5)
        ax_bev.set_xlabel("Lateral X (meters)")
        ax_bev.set_ylabel("Longitudinal Y (meters)")
        ax_bev.plot(0, 0, marker='^', color='black', markersize=15, label='Ego Vehicle')

        for box in cand_boxes:
            c_row = box['row']
            c_tid = box['track_id']

            if pd.notna(c_row.get('x_3d')) and pd.notna(c_row.get('yaw_3d')):
                V_x, V_y = c_row['x_3d'], c_row['y_3d']
                yaw = c_row['yaw_3d']
                W   = c_row.get('width_3d',  2.0)
                L   = c_row.get('length_3d', 5.0)

                c_x = [-W/2,  W/2,  W/2, -W/2, -W/2]
                c_y = [ L/2,  L/2, -L/2, -L/2,  L/2]

                box_pts = []
                for bx, by in zip(c_x, c_y):
                    rx = np.cos(yaw) * bx - np.sin(yaw) * by
                    ry = np.sin(yaw) * bx + np.cos(yaw) * by
                    box_pts.append([V_x + rx, V_y + ry])
                box_pts = np.array(box_pts)

                is_winner = (winner is not None and c_tid == int(winner['track_id']))
                b_color  = '#00FF00' if is_winner else 'cyan'
                l_width  = 3        if is_winner else 1
                l_style  = '-'      if is_winner else '--'
                b_label  = (f"Winner ID: {c_tid}" if is_winner
                            else f"Candidate ID: {c_tid}")

                ax_bev.plot(box_pts[:, 0], box_pts[:, 1],
                            color=b_color, linewidth=l_width,
                            linestyle=l_style, label=b_label)

        # ── BEV: Indicator marker ─────────────────
        if plot_cx3d is not None and plot_cy3d is not None:
            winner_side = m_data['winner_side']
            m_color = 'red'
            if winner_side is not None:
                if 'LEFT' in winner_side:    m_color = 'gold'
                elif 'RIGHT' in winner_side: m_color = 'orange'
            ax_bev.plot(plot_cx3d, plot_cy3d,
                        marker='*', color=m_color, markersize=16,
                        markeredgecolor='black', linestyle='None',
                        label=f"Mask {m_idx} {tag_str} [{winner_side}]")
        else:
            ax_bev.text(0.5, 0.05, f"Mask {m_idx}: No 3D data",
                        color='red', ha='center', transform=ax_bev.transAxes, fontsize=9)

        ax_bev.set_aspect('equal', adjustable='datalim')
        handles, labels = ax_bev.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax_bev.legend(by_label.values(), by_label.keys(), loc='upper right')

        plt.tight_layout()
        plt.show()


from PIL import Image

# =============================================================================
# SEGMENTATION EXPERIMENTS (SAM 3 Inference & Ablations)
# =============================================================================

def run_mask_threshold_ablation(image_path, cam_name, calib_data, generate_sam3_masks, processor, model, device, text_prompt="car headlight", fixed_conf=0.30):
    """
    Ablation Grid 1: Varying Mask Threshold (0.1 to 0.9) with fixed Confidence.
    """
    undistort_function = calib_data['cameras'][cam_name]['undistort_function']
    raw_img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
    flat_img = undistort_function(img_rgb)
    pil_image = Image.fromarray(flat_img)

    steps = np.arange(0.1, 1.0, 0.1)
    print("Starting Ablation Grid 1: Varying Mask Threshold...")

    fig1, axs1 = plt.subplots(9, 1, figsize=(16, 60))
    fig1.suptitle(f"Confidence Threshold: {fixed_conf}", fontsize=14, fontweight='bold')

    for idx, m_thresh in enumerate(steps):
        m_val = round(m_thresh, 1)
        ax = axs1[idx]
        
        masks_t, scores_t = generate_sam3_masks(
            image_path=pil_image, 
            text_prompt=text_prompt, 
            exclude_prompt=None,   
            processor=processor, model=model, device=device, 
            conf_threshold=fixed_conf, mask_threshold=m_val
        )
        
        ax.imshow(pil_image)
        ax.axis('off')
        ax.set_title(f"Mask Threshold: {m_val}  |  Found: {len(masks_t)}", fontsize=10, fontweight='bold')
        
        if len(masks_t) > 0:
            mask_overlay = np.zeros((pil_image.size[1], pil_image.size[0], 4), dtype=np.float32)
            for m in masks_t:
                mask_np = m.cpu().numpy()
                mask_overlay[mask_np > 0] = [0, 1, 1, 0.6]  # Cyan overlay
            ax.imshow(mask_overlay)

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.show()

def run_conf_threshold_ablation(image_path, cam_name, calib_data, generate_sam3_masks, processor, model, device, text_prompt="car taillight", fixed_mask=0.60):
    """
    Ablation Grid 2: Varying Confidence Threshold (0.1 to 0.9) with fixed Mask threshold.
    """
    undistort_function = calib_data['cameras'][cam_name]['undistort_function']
    raw_img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
    flat_img = undistort_function(img_rgb)
    pil_image = Image.fromarray(flat_img)

    steps = np.arange(0.1, 1.0, 0.1)
    print("Starting Ablation Grid 2: Varying Confidence Threshold...")

    fig1, axs1 = plt.subplots(9, 1, figsize=(16, 60))
    fig1.suptitle(f"Mask Threshold: {fixed_mask}", fontsize=14, fontweight='bold')

    for idx, c_thresh in enumerate(steps):
        c_val = round(c_thresh, 1)
        ax = axs1[idx]
        
        masks_t, scores_t = generate_sam3_masks(
            image_path=pil_image, 
            text_prompt=text_prompt, 
            exclude_prompt=None,   
            processor=processor, model=model, device=device, 
            conf_threshold=c_val, mask_threshold=fixed_mask
        )
        
        ax.imshow(pil_image)
        ax.axis('off')
        ax.set_title(f"Conf Threshold: {c_val}  |  Found: {len(masks_t)}", fontsize=10, fontweight='bold')
        
        if len(masks_t) > 0:
            mask_overlay = np.zeros((pil_image.size[1], pil_image.size[0], 4), dtype=np.float32)
            for m in masks_t:
                mask_np = m.cpu().numpy()
                mask_overlay[mask_np > 0] = [1, 0, 1, 0.6]  # Magenta overlay
            ax.imshow(mask_overlay)

    plt.tight_layout(rect=[0, 0, 1, 0.98])
    plt.show()

def run_single_sam3_inference(image_path, cam_name, calib_data, generate_sam3_masks, processor, model, device, text_prompt="car taillight", exclude_prompt=None, conf_threshold=0.5, mask_threshold=0.6):
    """
    Run a single SAM3 Inference with specific tunable parameters and plot the resulting masks.
    """
    undistort_function = calib_data['cameras'][cam_name]['undistort_function']
    raw_img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)
    flat_img = undistort_function(img_rgb)
    pil_flat_img = Image.fromarray(flat_img)

    target_masks, target_scores = generate_sam3_masks(
        image_path=pil_flat_img, 
        text_prompt=text_prompt, 
        exclude_prompt=exclude_prompt,
        processor=processor,
        model=model,
        device=device,
        conf_threshold=conf_threshold, 
        mask_threshold=mask_threshold
    )

    masks_cpu = target_masks.cpu().numpy()
    scores_cpu = target_scores.cpu().numpy()

    fig, ax = plt.subplots(1, 1, figsize=(16, 9))
    fig.patch.set_facecolor('white')

    ax.imshow(flat_img)
    ax.set_title(f"SAM 3 Masks | Prompt: '{text_prompt}'", fontsize=18, color='black', fontweight='bold')
    ax.axis('off')

    legend_elements = []
    if len(masks_cpu) == 0:
        print("No masks detected with the current thresholds.")
    else:
        for i, (mask, score) in enumerate(zip(masks_cpu, scores_cpu)):
            if mask.sum() == 0:
                continue
                
            solid_color = np.random.random(3)
            overlay_color = np.concatenate([solid_color, [0.8]]) 
            
            h, w = mask.shape
            color_overlay = np.zeros((h, w, 4))
            color_overlay[mask > 0] = overlay_color
            ax.imshow(color_overlay)
            
            patch = mpatches.Patch(
                color=solid_color, 
                label=f'Mask {i+1}: {score:.2f}'
            )
            legend_elements.append(patch)

    if legend_elements:
        ax.legend(
            handles=legend_elements,
            loc='upper right',
            title="Confidence Scores",
            title_fontsize=12,
            fontsize=10,
            facecolor='white',
            labelcolor='black',
            edgecolor='none',
            framealpha=0.8,
            borderpad=1
        )

    plt.tight_layout()
    plt.show()
