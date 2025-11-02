# import cv2
# import csv
# import numpy as np
# from collections import defaultdict
# import os

# # ---------------- Feature Extractor ---------------- #
# class FeatureExtractor:
#     def __init__(self, fps=30):
#         self.track_history = defaultdict(list)  # track_id -> [(frame_id, cx, cy, speed, ax, ay)]
#         self.fps = fps

#     def extract_features(self, track_id, bbox, frame_id):
#         # Center of bbox
#         cx = (bbox[0] + bbox[2]) / 2
#         cy = (bbox[1] + bbox[3]) / 2

#         features = {
#             "track_id": track_id,
#             "frame_id": frame_id,
#             "cx": cx,
#             "cy": cy,
#             "vx": None,
#             "vy": None,
#             "speed": None,
#             "ax": None,
#             "ay": None,
#             "jerk": None,
#             "direction": None
#         }

#         history = self.track_history[track_id]
#         history.append((frame_id, cx, cy))

#         # Velocity & speed
#         if len(history) >= 2:
#             (f1, x1, y1), (f2, x2, y2) = history[-2], history[-1]
#             dt = (f2 - f1) / self.fps
#             vx = (x2 - x1) / dt
#             vy = (y2 - y1) / dt
#             speed = np.sqrt(vx**2 + vy**2)
#             direction = np.degrees(np.arctan2(vy, vx))

#             features.update({
#                 "vx": vx, "vy": vy,
#                 "speed": speed,
#                 "direction": direction
#             })

#         # Acceleration
#         if len(history) >= 3:
#             (f0, x0, y0), (f1, x1, y1), (f2, x2, y2) = history[-3], history[-2], history[-1]
#             dt = (f2 - f0) / self.fps
#             ax = ((x2 - x1) - (x1 - x0)) / dt
#             ay = ((y2 - y1) - (y1 - y0)) / dt
#             features.update({"ax": ax, "ay": ay})

#             # Jerk (change in acceleration magnitude)
#             prev_speed = np.sqrt((x1 - x0)**2 + (y1 - y0)**2) / ((f1 - f0) / self.fps)
#             curr_speed = np.sqrt((x2 - x1)**2 + (y2 - y1)**2) / ((f2 - f1) / self.fps)
#             if prev_speed is not None and curr_speed is not None:
#                 jerk = (curr_speed - prev_speed) / ((f2 - f0) / self.fps)
#                 features.update({"jerk": jerk})

#         return features


# # ---------------- Storage ---------------- #
# class FeatureStorage:
#     def __init__(self, filename="../output/vehicle_features.csv"):
#         self.filename = filename
#         self.initialized = False
#         os.makedirs(os.path.dirname(self.filename), exist_ok=True)

#     def save_features(self, features):
#         write_header = not self.initialized
#         with open(self.filename, mode="a", newline="") as f:
#             writer = csv.DictWriter(f, fieldnames=features.keys())
#             if write_header:
#                 writer.writeheader()
#                 self.initialized = True
#             writer.writerow(features)


# # ---------------- Example Usage ---------------- #
# if __name__ == "__main__":
#     feature_extractor = FeatureExtractor(fps=30)
#     storage = FeatureStorage("../output/vehicle_features.csv")

#     # Dummy example (replace with real detections later)
#     detections = [
#         (1, (100, 200, 150, 250), 1),
#         (1, (110, 210, 160, 260), 2),
#         (1, (130, 230, 180, 280), 3),
#     ]

#     for track_id, bbox, frame_id in detections:
#         features = feature_extractor.extract_features(track_id, bbox, frame_id)
#         storage.save_features(features)
#         print(features)






# 

# aggregate_features.py
import pandas as pd
import numpy as np
import os
from sklearn.decomposition import PCA

INPUT_CSV = "../output/intermediate.csv"
OUTPUT_CSV = "../output/driver_behavior.csv"

def estimate_road_angle_deg(df, min_movement=0.5):
    """
    Estimate dominant road orientation (degrees) using PCA on movement vectors.
    Uses rows where the object has moved more than `min_movement` meters between frames.
    """
    if df.empty:
        return 0.0
    pts = df[["x_m", "y_m"]].dropna().values
    if len(pts) < 2:
        return 0.0
    # center and run PCA
    pca = PCA(n_components=2)
    pca.fit(pts)
    # principal component vector (x, y)
    pc = pca.components_[0]
    angle_rad = np.arctan2(pc[1], pc[0])
    angle_deg = np.degrees(angle_rad)
    return float(angle_deg % 360)

def angle_diff(a, b):
    """Normalized smallest difference between angles in degrees."""
    d = np.abs(a - b) % 360
    return np.where(d > 180, 360 - d, d)

def recompute_from_positions(group):
    """Recompute speed, acc, dir when missing, using x_m,y_m,time_s."""
    g = group.copy().sort_values("frame").reset_index(drop=True)
    t = g["time_s"].to_numpy(dtype=float)
    x = g["x_m"].to_numpy(dtype=float)
    y = g["y_m"].to_numpy(dtype=float)

    # time diffs
    dt = np.diff(t)
    dt[dt == 0] = np.nan  # avoid div by zero, will propagate NaN

    # displacement
    dx = np.diff(x)
    dy = np.diff(y)
    dist = np.sqrt(dx**2 + dy**2)
    speed = np.concatenate(([np.nan], dist / dt))  # align: speed at index i corresponds to movement from i-1 -> i

    # acceleration from speed
    acc = np.concatenate(([np.nan], np.diff(speed) / dt)) if len(speed) > 1 else np.array([np.nan]*len(speed))

    # direction heading (degrees) computed from displacement vector
    dir_deg = np.full(len(g), np.nan)
    vec_angles = np.degrees(np.arctan2(dy, dx))  # [-180, 180]
    vec_angles = (vec_angles + 360) % 360
    dir_deg[1:] = vec_angles  # first frame no previous movement

    # insert back into group
    g["speed_m_s_recomputed"] = speed
    g["acc_m_s2_recomputed"] = acc
    g["dir_deg_recomputed"] = dir_deg
    return g

def compute_lane_changes(group,
                         road_angle_deg,
                         lane_width_m=3.5,
                         lateral_threshold_m=None,
                         smooth_window_traj=3,
                         smooth_window_dir=5):
    """
    Compute lane change counts combining lateral displacement and smoothed heading.
    - road_angle_deg: orientation of road axis (degrees).
    - lane_width_m: typical lane width to set a threshold.
    - lateral_threshold_m: if None use lane_width_m / 2.
    Returns integer lane_changes.
    """
    if lateral_threshold_m is None:
        lateral_threshold_m = lane_width_m / 2.0

    g = group.copy().sort_values("frame").reset_index(drop=True)
    if len(g) < 2:
        return 0

    # If x_m,y_m exist, median filter trajectory to reduce jitter
    g["x_m_filt"] = g["x_m"].rolling(smooth_window_traj, center=True, min_periods=1).median()
    g["y_m_filt"] = g["y_m"].rolling(smooth_window_traj, center=True, min_periods=1).median()

    # compute per-step displacement (from i-1 -> i)
    dx = np.diff(g["x_m_filt"].to_numpy(dtype=float))
    dy = np.diff(g["y_m_filt"].to_numpy(dtype=float))

    # road axis unit vector (along road)
    rad = np.radians(road_angle_deg)
    ux = np.cos(rad)
    uy = np.sin(rad)

    # lateral displacement per step = |v dot n| where n is unit normal
    # normal vector n = (-uy, ux) (90 degrees rotated)
    nx, ny = -uy, ux
    lateral_step = np.abs(dx * nx + dy * ny)  # absolute lateral movement per step (meters)
    lateral_cumsum = np.concatenate(([0.0], np.cumsum(lateral_step)))  # length = len(g)

    # smooth direction if available
    if "dir_deg" in g.columns and g["dir_deg"].notna().sum() > 0:
        g["dir_smooth"] = g["dir_deg"].rolling(smooth_window_dir, min_periods=1).median()
    else:
        g["dir_smooth"] = g.get("dir_deg_recomputed", pd.Series([np.nan]*len(g)))

    dirs = g["dir_smooth"].to_numpy(dtype=float)

    # count lane changes when cumulative lateral delta since last change > threshold and angle change supports it
    lane_changes = 0
    last_lateral_pos = 0.0
    last_reported_frame_idx = 0

    for i in range(1, len(g)):
        lateral_since_last = lateral_cumsum[i] - last_lateral_pos
        # compute angle diff robustly handling NaNs
        prev_dir = dirs[i-1] if not np.isnan(dirs[i-1]) else None
        curr_dir = dirs[i] if not np.isnan(dirs[i]) else None
        ang_diff = None
        if prev_dir is not None and curr_dir is not None:
            ang_diff = float(angle_diff(curr_dir, prev_dir))

        # rule: lateral movement exceeded threshold and optionally angle change > 15 deg
        if lateral_since_last >= lateral_threshold_m and (ang_diff is None or ang_diff > 12):
            lane_changes += 1
            last_lateral_pos = lateral_cumsum[i]
            last_reported_frame_idx = i

    return int(lane_changes)

def compute_behavior_metrics(df):
    results = []

    # required columns in your intermediate.csv
    expected_cols = {"frame", "time_s", "track_id", "x_m", "y_m", "speed_m_s", "acc_m_s2", "dir_deg"}
    # sometimes column names may be like cx_px, cy_px etc. Ensure x_m,y_m are present.
    if not {"x_m", "y_m"}.issubset(set(df.columns)):
        raise KeyError("input file must contain x_m and y_m columns (meters coords).")

    # estimate road angle globally using all points with movement
    road_angle_deg = estimate_road_angle_deg(df)
    print(f"Estimated road angle (deg): {road_angle_deg:.2f}")

    # iterate per track
    for tid, group in df.groupby("track_id"):
        g = group.sort_values("frame").reset_index(drop=True).copy()

        # if speed/acc/dir are missing often, recompute them per-track using positions
        missing_speed_frac = g["speed_m_s"].isna().mean() if "speed_m_s" in g.columns else 1.0
        missing_acc_frac = g["acc_m_s2"].isna().mean() if "acc_m_s2" in g.columns else 1.0
        missing_dir_frac = g["dir_deg"].isna().mean() if "dir_deg" in g.columns else 1.0

        if missing_speed_frac > 0.2 or missing_acc_frac > 0.2 or missing_dir_frac > 0.2:
            # recompute when many values missing
            recomputed = recompute_from_positions(g)
            # prefer original if present, otherwise fallback
            if "speed_m_s" in g.columns:
                g["speed_m_s"] = g["speed_m_s"].fillna(recomputed["speed_m_s_recomputed"])
            else:
                g["speed_m_s"] = recomputed["speed_m_s_recomputed"]
            if "acc_m_s2" in g.columns:
                g["acc_m_s2"] = g["acc_m_s2"].fillna(recomputed["acc_m_s2_recomputed"])
            else:
                g["acc_m_s2"] = recomputed["acc_m_s2_recomputed"]
            if "dir_deg" in g.columns:
                g["dir_deg"] = g["dir_deg"].fillna(recomputed["dir_deg_recomputed"])
            else:
                g["dir_deg"] = recomputed["dir_deg_recomputed"]

        # basic smoothing of trajectory and direction
        g["x_m"] = g["x_m"].astype(float)
        g["y_m"] = g["y_m"].astype(float)
        g["speed_m_s"] = pd.to_numeric(g["speed_m_s"], errors="coerce")
        g["acc_m_s2"] = pd.to_numeric(g["acc_m_s2"], errors="coerce")
        g["dir_deg"] = pd.to_numeric(g["dir_deg"], errors="coerce")

        # compute jerk as derivative of acc wrt time
        times = g["time_s"].to_numpy(dtype=float)
        acc = g["acc_m_s2"].to_numpy(dtype=float)
        jerk = np.full_like(acc, np.nan)
        if len(times) > 1:
            dt = np.diff(times)
            dt[dt == 0] = np.nan
            jerk_vals = np.diff(acc) / dt
            jerk[1:] = jerk_vals

        g["jerk"] = jerk

        # lane changes (robust)
        try:
            lane_changes = compute_lane_changes(g, road_angle_deg)
        except Exception as e:
            lane_changes = 0

        # straightness
        if len(g) > 1:
            start = np.array([g.iloc[0]["x_m"], g.iloc[0]["y_m"]], dtype=float)
            end = np.array([g.iloc[-1]["x_m"], g.iloc[-1]["y_m"]], dtype=float)
            direct_dist = np.linalg.norm(end - start)
            traveled_dist = np.nansum(np.linalg.norm(np.diff(g[["x_m", "y_m"]].to_numpy(), axis=0), axis=1))
            straightness = float(direct_dist / traveled_dist) if traveled_dist > 0 else 1.0
        else:
            straightness = 1.0

        # stop ratio: fraction of frames with speed below threshold
        speeds = g["speed_m_s"].to_numpy(dtype=float)
        stop_ratio = float(np.nanmean(speeds < 0.5)) if len(speeds) > 0 else 0.0

        # jerk stats (ignore NaNs)
        jerks = g["jerk"][~np.isnan(g["jerk"])].astype(float)
        avg_jerk = float(np.nanmean(np.abs(jerks))) if jerks.size > 0 else 0.0
        max_jerk = float(np.nanmax(np.abs(jerks))) if jerks.size > 0 else 0.0

        # speed stats
        speeds_valid = speeds[~np.isnan(speeds)]
        avg_speed = float(np.nanmean(speeds_valid)) if speeds_valid.size > 0 else 0.0
        max_speed = float(np.nanmax(speeds_valid)) if speeds_valid.size > 0 else 0.0

        results.append({
            "track_id": int(tid),
            "lane_changes": int(lane_changes),
            "straightness": float(straightness),
            "stop_ratio": float(stop_ratio),
            "avg_speed_m_s": float(avg_speed),
            "max_speed_m_s": float(max_speed),
            "avg_jerk": float(avg_jerk),
            "max_jerk": float(max_jerk),
            "frames_seen": int(len(g))
        })

    return pd.DataFrame(results)

if __name__ == "__main__":
    if not os.path.exists(INPUT_CSV):
        print(f"❌ Input file {INPUT_CSV} not found. Run feature_extraction.py first.")
        exit(1)

    df = pd.read_csv(INPUT_CSV)
    print(f"✅ Loaded {len(df)} rows from {INPUT_CSV}")

    # Quick column sanity
    print("\nColumns found:", list(df.columns[:20]))
    missing_perc = df.isna().mean() * 100
    print("\nMissing value percentage per column:\n", missing_perc.round(2))

    # If critical columns have too many missing values, inform user (but still attempt recompute)
    critical = ["x_m", "y_m", "time_s"]
    for c in critical:
        if c not in df.columns:
            print(f"❌ Critical column missing: {c}. Cannot proceed.")
            exit(1)

    # compute and save
    results = compute_behavior_metrics(df)
    os.makedirs(os.path.dirname(OUTPUT_CSV) or ".", exist_ok=True)
    results.to_csv(OUTPUT_CSV, index=False)
    print(f"\n✅ Driver behavior metrics saved to {OUTPUT_CSV}")
    print(results.head())
