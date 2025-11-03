# src/driver_behavior_dataset.py
import os, math, numpy as np, pandas as pd
from typing import List, Optional, Tuple
from sklearn.preprocessing import RobustScaler

# ---------- Config (tweakable) ----------
FPS = 25.0   # used if frame->time mapping required
WINDOW_SIZE = 32   # frames per sequence (example)
STRIDE = 8
MIN_FRAMES_PER_TRACK = 6

# Heuristic thresholds (Seraj-style example defaults) - tune these!
HARSH_BRAKE_ACC = -3.0       # m/s^2
HARSH_ACCEL_ACC = 3.0        # m/s^2
HIGH_JERK = 4.0              # m/s^3
YAW_RATE_THRESH = 30.0       # deg/s for aggressive steering
HEADWAY_THRESH_S = 0.8       # seconds, small gap considered aggressive
LATERAL_DISP_THRESH_M = 0.5  # meters

# ----------------- utilities -----------------
def safe(x, default=0.0):
    try:
        return float(x)
    except:
        return default

def compute_pairwise_headway(track_df, all_tracks_df):
    """
    Estimate headway (s) to leader at same approximate lane by selecting vehicle
    with similar x/y direction ahead in motion direction and smaller distance along motion axis.
    This is an approximate heuristic — good when camera view is roughly along lane axis.
    Returns column 'headway_s' for the same index order as track_df.
    """
    # We'll approximate leader by minimal longitudinal distance ahead: use x_m if motion mostly left-right,
    # fallback to pixel cx_px if x_m missing.
    if "x_m" in track_df.columns and track_df["x_m"].notna().any():
        pos_col = "x_m"
        global_pos = all_tracks_df[["frame","track_id","x_m","y_m"]].copy()
    else:
        pos_col = "cx_px"
        global_pos = all_tracks_df[["frame","track_id","cx_px","cy_px"]].copy()

    # Build map: frame -> list of (track_id, pos)
    headways = []
    for idx, row in track_df.iterrows():
        f = row["frame"]
        tid = row["track_id"]
        pos = safe(row.get(pos_col, 0.0))
        # candidates at same frame
        cand = global_pos[global_pos["frame"] == f]
        if cand.empty:
            headways.append(np.nan)
            continue
        # compute longitudinal difference: candidate_pos - pos (positive = ahead)
        cand_pos = cand[pos_col].values
        diffs = cand_pos - pos
        # consider only ahead vehicles
        ahead_mask = diffs > 0.0  # depends on camera orientation — you may invert if needed
        if not ahead_mask.any():
            headways.append(np.nan)
            continue
        ahead = cand[ahead_mask]
        # choose closest ahead (min diff)
        ahead_idx = np.argmin(diffs[ahead_mask])
        leader = ahead.iloc[ahead_idx]
        # approximate leader speed from its recent data (not precise) -> use 1/dt? fallback to none
        # as a cheap approximation, compute distance / avg speed ~ headway seconds; here we assume avg speed ~ own speed
        dist = float(leader[pos_col] - pos)
        own_speed = safe(row.get("speed_m_s", np.nan), np.nan)
        if np.isnan(own_speed) or own_speed <= 0.001:
            headways.append(np.nan)
        else:
            headways.append(dist / own_speed)
    return np.array(headways)

# ----------------- feature calculation per track -----------------
def per_track_time_features(track_df: pd.DataFrame, all_df: pd.DataFrame) -> pd.DataFrame:
    """
    Given one track's frames sorted by time, compute per-frame features:
    speed, accel, jerk, dir_deg, yaw_rate, headway_s, lateral_disp (if lane center known), bbox_area.
    Returns a DataFrame with these columns aligned to the original frames.
    """
    df = track_df.sort_values("time_s").reset_index(drop=True).copy()
    n = len(df)
    df["speed_m_s"] = pd.to_numeric(df["speed_m_s"], errors="coerce")
    df["acc_m_s2"] = pd.to_numeric(df["acc_m_s2"], errors="coerce")
    # fill missing speed from x_m/y_m if available
    if df["speed_m_s"].isna().all() and ("x_m" in df.columns and "y_m" in df.columns):
        sp = []
        for i in range(n):
            if i == 0:
                sp.append(np.nan)
            else:
                dt = safe(df.loc[i,"time_s"] - df.loc[i-1,"time_s"], 1.0/FPS)
                dx = safe(df.loc[i,"x_m"] - df.loc[i-1,"x_m"], 0.0)
                dy = safe(df.loc[i,"y_m"] - df.loc[i-1,"y_m"], 0.0)
                sp.append(math.hypot(dx,dy) / (dt if dt>0 else 1.0))
        df["speed_m_s"] = sp
    # compute acceleration if missing from speed
    if df["acc_m_s2"].isna().all() and "speed_m_s" in df.columns:
        acc = []
        for i in range(n):
            if i == 0:
                acc.append(np.nan)
            else:
                dt = safe(df.loc[i,"time_s"] - df.loc[i-1,"time_s"], 1.0/FPS)
                s0 = safe(df.loc[i-1,"speed_m_s"], np.nan)
                s1 = safe(df.loc[i,"speed_m_s"], np.nan)
                if np.isnan(s0) or np.isnan(s1):
                    acc.append(np.nan)
                else:
                    acc.append((s1 - s0) / (dt if dt>0 else 1.0))
        df["acc_m_s2"] = acc
    # jerk
    jerk = []
    for i in range(n):
        if i < 2:
            jerk.append(np.nan)
        else:
            dt = safe(df.loc[i,"time_s"] - df.loc[i-1,"time_s"], 1.0/FPS)
            a0 = safe(df.loc[i-1,"acc_m_s2"], np.nan)
            a1 = safe(df.loc[i,"acc_m_s2"], np.nan)
            if np.isnan(a0) or np.isnan(a1):
                jerk.append(np.nan)
            else:
                jerk.append((a1 - a0) / (dt if dt>0 else 1.0))
    df["jerk_m_s3"] = jerk
    # yaw rate from dir_deg
    yaw = []
    for i in range(n):
        if i == 0:
            yaw.append(np.nan)
        else:
            d0 = df.loc[i-1].get("dir_deg", np.nan)
            d1 = df.loc[i].get("dir_deg", np.nan)
            if np.isnan(d0) or np.isnan(d1):
                yaw.append(np.nan)
            else:
                d = float(d1) - float(d0)
                if d > 180: d -= 360
                if d < -180: d += 360
                dt = safe(df.loc[i,"time_s"] - df.loc[i-1,"time_s"], 1.0/FPS)
                yaw.append(d / (dt if dt>0 else 1.0))
    df["yawrate_deg_s"] = yaw
    # bbox area if bbox columns present
    if all(col in df.columns for col in ["bbox_l","bbox_t","bbox_r","bbox_b"]):
        df["bbox_area"] = (df["bbox_r"] - df["bbox_l"]) * (df["bbox_b"] - df["bbox_t"])
    else:
        df["bbox_area"] = np.nan
    # headway (approx)
    df["headway_s"] = compute_pairwise_headway(df, all_df)
    # lateral displacement — placeholder: difference from median cx_px (lane center proxy)
    if "cx_px" in df.columns:
        median_cx = df["cx_px"].median()
        df["lateral_disp_m"] = (df["cx_px"] - median_cx)  # still pixels unless converted to meters externally
    else:
        df["lateral_disp_m"] = np.nan
    return df

# ----------------- auto-label heuristics -----------------
def label_hostile_events(per_frame_df: pd.DataFrame) -> np.ndarray:
    """
    Returns boolean array length n of hostile events (True = hostile at that time).
    Heuristics:
      - harsh braking: acc < HARSH_BRAKE_ACC
      - harsh accel: acc > HARSH_ACCEL_ACC
      - high jerk: abs(jerk) > HIGH_JERK
      - extreme yaw: abs(yawrate) > YAW_RATE_THRESH
      - headway violation: headway_s < HEADWAY_THRESH_S
      - lateral large: abs(lateral_disp_m) > LATERAL_DISP_THRESH_M
    Combine them: if any of the main ones trigger in a short window -> hostile.
    """
    df = per_frame_df
    n = len(df)
    hostile = np.zeros(n, dtype=bool)
    for i in range(n):
        a = safe(df.loc[i,"acc_m_s2"], np.nan)
        j = safe(df.loc[i,"jerk_m_s3"], np.nan)
        y = safe(df.loc[i,"yawrate_deg_s"], np.nan)
        h = safe(df.loc[i,"headway_s"], np.nan)
        lat = safe(df.loc[i,"lateral_disp_m"], np.nan)
        hit = False
        if not np.isnan(a) and a <= HARSH_BRAKE_ACC:
            hit = True
        if not np.isnan(a) and a >= HARSH_ACCEL_ACC:
            hit = True
        if not np.isnan(j) and abs(j) >= HIGH_JERK:
            hit = True
        if not np.isnan(y) and abs(y) >= YAW_RATE_THRESH:
            hit = True
        if not np.isnan(h) and h <= HEADWAY_THRESH_S:
            hit = True
        if not np.isnan(lat) and abs(lat) >= LATERAL_DISP_THRESH_M:
            hit = True
        hostile[i] = hit
    return hostile

# ----------------- sequence generator -----------------
def build_sequences(intermediate_csv: str,
                    window: int = WINDOW_SIZE,
                    stride: int = STRIDE,
                    label_mode: str = "heuristic") -> Tuple[List[np.ndarray], List[int], List[int], List[int]]:
    """
    Build sliding-window sequences (windows of per-frame features) and labels.
    label_mode:
       - "heuristic": auto-label using label_hostile_events (binary)
       - "external": expects external events in a column 'event_hostile' in csv
    Returns:
       X_list: list of (T x F) arrays
       y_list: list of binary labels (1=hostile in window else 0) -- label for short-term event detection
       track_ids: corresponding track_id for each sequence
       frame_idxs: index (frame/time) of last frame in sequence
    """
    all_df = pd.read_csv(intermediate_csv)
    # ensure time_s exists
    if "time_s" not in all_df.columns:
        if "frame" in all_df.columns:
            all_df["time_s"] = all_df["frame"] / FPS
        elif "frame_id" in all_df.columns:
            all_df["time_s"] = all_df["frame_id"] / FPS
    # group by track
    X_list, y_list, track_ids, frame_idxs = [], [], [], []
    # precompute features per track
    for tid, group in all_df.groupby("track_id"):
        if len(group) < MIN_FRAMES_PER_TRACK:
            continue
        pf = per_track_time_features(group, all_df)
        # label array per frame
        if label_mode == "heuristic":
            hostile_flags = label_hostile_events(pf)
        elif label_mode == "external" and "event_hostile" in pf.columns:
            hostile_flags = pf["event_hostile"].astype(bool).values
        else:
            hostile_flags = np.zeros(len(pf), dtype=bool)
        # build sliding windows
        feats = []
        # choose features to include per time-step
        feat_cols = ["speed_m_s","acc_m_s2","jerk_m_s3","yawrate_deg_s","headway_s","lateral_disp_m","bbox_area"]
        for c in feat_cols:
            if c not in pf.columns:
                pf[c] = np.nan
        arr = pf[feat_cols].fillna(0.0).values.astype(np.float32)
        for start in range(0, max(1, len(arr)-window+1), stride):
            end = start + window
            if end > len(arr):
                break
            win = arr[start:end]  # window x features
            # label: 1 if any hostile flags in this window (short-term event), else 0
            lab = 1 if hostile_flags[start:end].any() else 0
            X_list.append(win)
            y_list.append(lab)
            track_ids.append(int(tid))
            # store last frame idx (for temporal mapping)
            frame_idxs.append(int(pf.iloc[end-1]["frame"] if "frame" in pf.columns else pf.iloc[end-1].name))
    return X_list, y_list, track_ids, frame_idxs

# ----------------- aggregator for long-term habit -----------------
def aggregate_track_events(pred_events_df: pd.DataFrame, per_track_features_df: pd.DataFrame = None):
    """
    Given per-window predictions (one row per window with 'track_id' and 'pred_hostile' 0/1),
    compute per-track aggregates:
      - rate_hostile_per_min, fraction_hostile_frames, avg_speed, lane_change_rate (if available), avg_jerk, etc.
    Returns DataFrame: track_id -> aggregated columns
    """
    # pred_events_df expected columns: ['track_id','window_start_time','window_end_time','pred_hostile']
    df = pred_events_df.copy()
    ag = []
    for tid, g in df.groupby("track_id"):
        total_windows = len(g)
        hostile = g["pred_hostile"].sum() if "pred_hostile" in g.columns else 0
        rate_per_window = hostile / total_windows if total_windows>0 else 0.0
        # find avg speed etc from per_track_features_df if provided
        avg_speed = np.nan
        lane_change_rate = np.nan
        avg_jerk = np.nan
        if per_track_features_df is not None and tid in per_track_features_df.index:
            row = per_track_features_df.loc[tid]
            avg_speed = row.get("avg_speed_m_s", np.nan)
            avg_jerk = row.get("avg_abs_jerk", np.nan)
        ag.append({
            "track_id": int(tid),
            "windows_seen": total_windows,
            "hostile_windows": int(hostile),
            "hostile_fraction": float(rate_per_window),
            "avg_speed_m_s": safe(avg_speed, 0.0),
            "avg_abs_jerk": safe(avg_jerk, 0.0),
            "lane_change_rate": safe(lane_change_rate, np.nan)
        })
    return pd.DataFrame(ag)
