# src/join_optical_with_vehicle.py
"""
Join optical flow windowed features (../output/optical_flow_aggregated.csv)
with per-window vehicle aggregates (vehicle_count, avg_speed, etc).
Outputs: ../output/joined_flow_vehicle_windows.csv

Behavior:
 - If ../output/intermediate.csv exists, use it (recommended).
 - Else, use per-frame synthetic files ../output/synth_from_summary/*.csv
 - Each vehicle frame has timestamp = frame_id / FPS (FPS guessed from optical file if present)
 - Matching is by window: optical rows have start_time_s / end_time_s; we aggregate vehicle frames that fall inside that interval.
"""
import os, glob, math
import pandas as pd
import numpy as np

OPT_FLOW_AGG = "../output/optical_flow_aggregated.csv"
INTERMEDIATE = "../output/intermediate.csv"
SYNTH_DIR = "../output/synth_from_summary"
OUT_JOINED = "../output/joined_flow_vehicle_windows.csv"
FPS_GUESS = 25.0  # fallback if needed

def load_optical_windows(path=OPT_FLOW_AGG):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Optical aggregation file not found: {path}")
    df = pd.read_csv(path)
    # Expect columns: start_time_s, end_time_s (or start_frame,end_frame)
    if "start_time_s" not in df.columns:
        # if start_frame/end_frame provided, compute times assuming FPS_GUESS
        if "start_frame" in df.columns and "end_frame" in df.columns:
            df["start_time_s"] = df["start_frame"] / FPS_GUESS
            df["end_time_s"] = df["end_frame"] / FPS_GUESS
        else:
            raise RuntimeError("optical_flow_aggregated.csv missing start_time_s or start_frame columns")
    return df

def load_vehicle_frames_from_intermediate(path=INTERMEDIATE):
    if not os.path.exists(path):
        return None
    df = pd.read_csv(path)
    # intermediate.csv expected columns: frame, time_s, track_id, cx, cy, x_m, y_m, speed_m_s, ...
    # Normalize column names
    if "time_s" not in df.columns and "frame" in df.columns:
        df["time_s"] = df["frame"] / FPS_GUESS
    return df

def load_vehicle_frames_from_synth(dirpath=SYNTH_DIR):
    files = sorted(glob.glob(os.path.join(dirpath, "*.csv")))
    if len(files) == 0:
        return None
    rows = []
    for f in files:
        tmp = pd.read_csv(f)
        # per-frame synth columns: track_id, frame_id, cx, cy, vx, vy, speed, ax, ay, jerk, direction
        # convert frame_id -> time_s using FPS_GUESS
        if "frame_id" in tmp.columns:
            tmp["time_s"] = tmp["frame_id"] / FPS_GUESS
        else:
            tmp["time_s"] = np.nan
        rows.append(tmp)
    df = pd.concat(rows, ignore_index=True)
    return df

def aggregate_vehicle_stats(frames_df, start_time, end_time):
    # frames_df contains rows with 'time_s', 'track_id', 'speed' or maybe 'speed_m_s'/'speed'
    block = frames_df[(frames_df["time_s"] >= start_time) & (frames_df["time_s"] <= end_time)]
    if len(block) == 0:
        return {"vehicle_count": 0, "avg_speed": 0.0, "median_speed": 0.0, "num_tracks": 0}
    # vehicle_count = unique vehicles present in the window
    vehicle_count = block["track_id"].nunique() if "track_id" in block.columns else 0
    # speeds: try common names
    sp_col = "speed"
    if "speed_m_s" in block.columns:
        sp_col = "speed_m_s"
    elif "speed" in block.columns:
        sp_col = "speed"
    elif "speed_m_s" in block.columns:
        sp_col = "speed_m_s"
    else:
        sp_col = None

    if sp_col is not None and sp_col in block.columns and block[sp_col].dropna().size>0:
        avg_speed = float(block[sp_col].replace([np.inf, -np.inf], np.nan).dropna().mean())
        median_speed = float(block[sp_col].median())
    else:
        avg_speed = 0.0
        median_speed = 0.0

    # approximate occupancy / density proxy: frames rows / area (we only provide rows)
    num_tracks = vehicle_count
    return {"vehicle_count": int(vehicle_count), "avg_speed": float(avg_speed), "median_speed": float(median_speed), "num_tracks": int(num_tracks)}

def main():
    print("Loading optical windows...")
    opt = load_optical_windows(OPT_FLOW_AGG)
    print("Optical windows:", len(opt))

    print("Trying to load intermediate tracking frames...")
    frames = load_vehicle_frames_from_intermediate(INTERMEDIATE)
    if frames is not None:
        print("Loaded intermediate frames:", len(frames))
    else:
        print("No intermediate.csv found, falling back to synthetic per-frame data...")
        frames = load_vehicle_frames_from_synth(SYNTH_DIR)
        if frames is None:
            raise FileNotFoundError("No per-frame vehicle data found (intermediate.csv or synth files).")
        print("Loaded synthetic frames:", len(frames))

    # ensure track_id column exists
    if "track_id" not in frames.columns:
        # try alternative names
        if "vehicle_id" in frames.columns:
            frames = frames.rename(columns={"vehicle_id":"track_id"})
        else:
            raise RuntimeError("Per-frame data missing track_id/vehicle_id column")

    # make sure time_s exists
    if "time_s" not in frames.columns:
        if "frame" in frames.columns:
            frames["time_s"] = frames["frame"] / FPS_GUESS
        elif "frame_id" in frames.columns:
            frames["time_s"] = frames["frame_id"] / FPS_GUESS
        else:
            raise RuntimeError("Per-frame data has no time/frame column to map to seconds")

    # iterate optical windows and compute vehicle agg stats
    joined_rows = []
    for idx, r in opt.iterrows():
        s = float(r["start_time_s"])
        e = float(r["end_time_s"])
        vehicle_stats = aggregate_vehicle_stats(frames, s, e)
        # flatten optical features for this window (keep all columns except start/end)
        opt_feats = r.to_dict()
        # drop large arrays like maybe cell names remain - keep columns
        row = {k: v for k, v in opt_feats.items()}
        # merge vehicle stats
        row.update(vehicle_stats)
        joined_rows.append(row)

    jdf = pd.DataFrame(joined_rows)
    # sanity: fill NaNs
    jdf = jdf.fillna(0.0)
    os.makedirs(os.path.dirname(OUT_JOINED), exist_ok=True)
    jdf.to_csv(OUT_JOINED, index=False)
    print("Saved joined dataset to", OUT_JOINED, "rows:", len(jdf))
    # print sample
    print(jdf.head().T)

if __name__ == "__main__":
    main()
