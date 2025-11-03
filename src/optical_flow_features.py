# src/optical_flow_features.py
"""
Compute dense optical flow features from a video and save CSVs for ML.

Outputs:
 - ../output/optical_flow_per_frame.csv   (frame-level optical flow features)
 - ../output/optical_flow_aggregated.csv  (window-aggregated features for modeling)
 - optional: ../output/optical_flow_vis.mp4 (visualization)

Usage:
    python src/optical_flow_features.py

Config at top of file.
"""
import cv2
import numpy as np
import pandas as pd
import os
import json
from math import atan2, degrees

# ----- CONFIG -----
VIDEO_PATH = "../input/vehicles.mp4"            # change if needed
OUT_DIR = "../output"
PER_FRAME_CSV = os.path.join(OUT_DIR, "optical_flow_per_frame.csv")
AGG_CSV = os.path.join(OUT_DIR, "optical_flow_aggregated.csv")
VIS_VIDEO = os.path.join(OUT_DIR, "optical_flow_vis.mp4")  # set None to disable
FPS = None   # if None, read video fps
GRID_ROWS = 3   # grid rows to aggregate flow into (rows x cols)
GRID_COLS = 5
ANGLE_BINS = 8
WINDOW_SEC = 5.0   # aggregation window size in seconds for AGG_CSV
SMOOTH_MA = 1      # moving-average frames for smoothing flow magnitudes (1 = none)

# Farneback params (tune if needed)
FB_PARAMS = dict(pyr_scale=0.5, levels=3, winsize=15, iterations=3, poly_n=5, poly_sigma=1.2, flags=0)

# Optional: polygon ROI drawing (interactive). Set to True to click polygon on first frame.
USE_INTERACTIVE_ROI = False

# If you have a precomputed mask image (same size as frames), set path here (else None)
ROI_MASK_PATH = None  # e.g. "../output/roi_mask.png"

os.makedirs(OUT_DIR, exist_ok=True)

# -----------------------
def draw_roi_and_get_mask(frame):
    pts = []
    tmp = frame.copy()
    win = "Draw polygon ROI - click points, ESC when done"
    def on_mouse(ev, x, y, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN:
            pts.append((x,y))
    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    while True:
        vis = tmp.copy()
        for p in pts:
            cv2.circle(vis, p, 4, (0,0,255), -1)
        if len(pts) >= 2:
            cv2.polylines(vis, [np.array(pts)], False, (0,255,0), 2)
        cv2.imshow(win, vis)
        k = cv2.waitKey(10) & 0xFF
        if k == 27:   # ESC done
            break
    cv2.destroyWindow(win)
    h, w = frame.shape[:2]
    mask = np.zeros((h,w), dtype=np.uint8)
    if len(pts) >= 3:
        cv2.fillPoly(mask, [np.array(pts, dtype=np.int32)], 255)
    else:
        mask[:] = 255
    return mask

def angle_histogram(ang_rad, mag, nbins=8):
    # ang_rad in radians [-pi, pi], mag weights
    ang_deg = np.degrees(ang_rad)
    bins = np.linspace(-180, 180, nbins+1)
    hist, _ = np.histogram(ang_deg, bins=bins, weights=mag)
    # normalize
    s = hist.sum()
    return (hist / s) if s > 0 else hist

def hsv_visualization(flow):
    # Convert flow to HSV image for visualization (OpenCV common pattern)
    mag, ang = cv2.cartToPolar(flow[...,0], flow[...,1], angleInDegrees=True)
    hsv = np.zeros((flow.shape[0], flow.shape[1], 3), dtype=np.uint8)
    hsv[...,0] = (ang / 2).astype(np.uint8)        # OpenCV hue 0..180
    hsv[...,1] = np.clip((mag * 8), 0, 255).astype(np.uint8)
    hsv[...,2] = np.clip((mag * 8), 0, 255).astype(np.uint8)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return bgr

def compute_grid_features(mag, ang, mask, gr=(GRID_ROWS, GRID_COLS), nbins=ANGLE_BINS):
    h, w = mag.shape
    rsz = (h // gr[0], w // gr[1])
    features = {}
    for ry in range(gr[0]):
        for rx in range(gr[1]):
            y0 = ry * rsz[0]
            x0 = rx * rsz[1]
            y1 = h if ry == gr[0]-1 else (ry+1)*rsz[0]
            x1 = w if rx == gr[1]-1 else (rx+1)*rsz[1]
            mcell = mag[y0:y1, x0:x1]
            acell = ang[y0:y1, x0:x1]
            maskcell = (mask[y0:y1, x0:x1] > 0) if mask is not None else np.ones_like(mcell, dtype=bool)
            mvals = mcell[maskcell]
            avals = acell[maskcell]
            key_prefix = f"r{ry}_c{rx}"
            if mvals.size == 0:
                features[f"{key_prefix}_mean_mag"] = 0.0
                features[f"{key_prefix}_std_mag"] = 0.0
                # angle histogram bins
                for b in range(nbins):
                    features[f"{key_prefix}_angbin_{b}"] = 0.0
                features[f"{key_prefix}_energy"] = 0.0
            else:
                features[f"{key_prefix}_mean_mag"] = float(np.mean(mvals))
                features[f"{key_prefix}_std_mag"] = float(np.std(mvals))
                hist = angle_histogram(avals, mvals, nbins=nbins)
                for b in range(nbins):
                    features[f"{key_prefix}_angbin_{b}"] = float(hist[b])
                features[f"{key_prefix}_energy"] = float(np.sum(mvals**2))
    return features

def main():
    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {VIDEO_PATH}")
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fps = FPS or video_fps
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Video opened: {VIDEO_PATH} | {width}x{height} @ {video_fps}fps (using {fps} for aggregation)")

    # get ROI mask
    ret, first = cap.read()
    if not ret:
        raise RuntimeError("Cannot read first frame")
    if ROI_MASK_PATH and os.path.exists(ROI_MASK_PATH):
        mask_img = cv2.imread(ROI_MASK_PATH, cv2.IMREAD_GRAYSCALE)
        if mask_img.shape[:2] != (height, width):
            mask_img = cv2.resize(mask_img, (width, height))
        mask = (mask_img > 128).astype(np.uint8) * 255
    elif USE_INTERACTIVE_ROI:
        mask = draw_roi_and_get_mask(first)
    else:
        mask = np.ones((height, width), dtype=np.uint8) * 255

    # Prepare writer for visualization
    writer = None
    if VIS_VIDEO:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(VIS_VIDEO, fourcc, video_fps, (width, height))
    prev_gray = cv2.cvtColor(first, cv2.COLOR_BGR2GRAY)
    frame_idx = 0
    rows = []

    # moving average buffer for magnitude smoothing if requested
    mag_buffer = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        # compute flow from prev->gray
        flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None, **FB_PARAMS)
        prev_gray = gray

        # compute magnitude & angle
        fx = flow[...,0]; fy = flow[...,1]
        mag, ang = cv2.cartToPolar(fx, fy, angleInDegrees=False)  # ang in radians
        # apply mask
        mask_bool = (mask > 0)
        mag_masked = mag * mask_bool
        ang_masked = ang

        # smoothing
        mag_buffer.append(mag_masked)
        if len(mag_buffer) > SMOOTH_MA:
            mag_buffer.pop(0)
        mag_smoothed = np.mean(mag_buffer, axis=0)

        # global stats
        masked_vals = mag_smoothed[mask_bool]
        mean_mag = float(np.mean(masked_vals)) if masked_vals.size>0 else 0.0
        std_mag = float(np.std(masked_vals)) if masked_vals.size>0 else 0.0
        energy = float(np.sum(masked_vals**2)) if masked_vals.size>0 else 0.0
        # global angle histogram weighted by mag
        global_ang_hist = angle_histogram(ang_masked[mask_bool], mag_smoothed[mask_bool], nbins=ANGLE_BINS)

        # grid features
        grid_feats = compute_grid_features(mag_smoothed, ang_masked, mask, gr=(GRID_ROWS, GRID_COLS), nbins=ANGLE_BINS)

        row = {
            "frame": frame_idx,
            "time_s": frame_idx / video_fps,
            "mean_mag": mean_mag,
            "std_mag": std_mag,
            "energy": energy
        }
        # add global angle bins
        for b in range(ANGLE_BINS):
            row[f"angbin_{b}"] = float(global_ang_hist[b])

        # append grid features
        row.update(grid_feats)
        rows.append(row)

        # visualization
        if writer is not None:
            vis = hsv_visualization(flow)
            # overlay ROI lightly
            overlay = vis.copy()
            overlay[mask==0] = (overlay[mask==0] * 0.25).astype(np.uint8)
            # draw grid lines
            for ry in range(GRID_ROWS):
                y = int((ry/GRID_ROWS) * height)
                cv2.line(overlay, (0,y), (width,y), (255,255,255), 1)
            for rx in range(GRID_COLS):
                x = int((rx/GRID_COLS) * width)
                cv2.line(overlay, (x,0), (x,height), (255,255,255), 1)
            writer.write(overlay)

        if frame_idx % 100 == 0:
            print(f"Processed frame {frame_idx}")

        frame_idx += 1

    cap.release()
    if writer is not None:
        writer.release()

    # save per-frame CSV
    df = pd.DataFrame(rows)
    df.to_csv(PER_FRAME_CSV, index=False)
    print("Saved per-frame optical flow features to", PER_FRAME_CSV)

    # Now aggregate per WINDOW_SEC into rows for modeling
    window_frames = max(1, int(window := max(1, int(round(WINDOW_SEC * video_fps)))))
    agg_rows = []
    for i in range(0, len(df), window_frames):
        block = df.iloc[i:i+window_frames]
        if len(block)==0:
            continue
        agg = {"start_frame": int(block["frame"].iloc[0]), "end_frame": int(block["frame"].iloc[-1]),
               "start_time_s": float(block["time_s"].iloc[0]), "end_time_s": float(block["time_s"].iloc[-1])}
        # aggregate simple stats
        agg["mean_mag_window"] = float(block["mean_mag"].mean())
        agg["std_mag_window"] = float(block["mean_mag"].std())
        agg["energy_window"] = float(block["energy"].sum())
        # for each angle bin compute mean over window
        for b in range(ANGLE_BINS):
            agg[f"angbin_{b}_mean"] = float(block[f"angbin_{b}"].mean())
            agg[f"angbin_{b}_std"] = float(block[f"angbin_{b}"].std())
        # add per-cell aggregated features: mean of per-frame cell means
        # detect keys for grid from first row
        grid_keys = [k for k in block.columns if k.startswith("r0_c0")]
        # collect all grid cell prefixes (r{y}_c{x})
        prefixes = sorted({ "_".join(k.split("_")[:2]) for k in block.columns if k.startswith("r") and "_c" in k})
        for p in prefixes:
            agg[f"{p}_mean_mag"] = float(block[f"{p}_mean_mag"].mean())
            agg[f"{p}_std_mag"] = float(block[f"{p}_std_mag"].mean())
            agg[f"{p}_energy"] = float(block[f"{p}_energy"].sum())
            # angle bin columns for cell
            for b in range(ANGLE_BINS):
                agg[f"{p}_angbin_{b}_mean"] = float(block[f"{p}_angbin_{b}"].mean())
        agg_rows.append(agg)

    if len(agg_rows)>0:
        dfagg = pd.DataFrame(agg_rows)
        dfagg.to_csv(AGG_CSV, index=False)
        print("Saved aggregated optical flow features to", AGG_CSV)
    else:
        print("No aggregated windows created (video too short?)")

if __name__ == "__main__":
    main()
