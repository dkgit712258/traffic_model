import os
import pandas as pd
import numpy as np
from glob import glob

SYNTH_DIR = "../output/synth_from_summary"
OUT_PATH = "../output/synth_vehicle_summaries.csv"

def aggregate_one(file_path):
    df = pd.read_csv(file_path)
    if "track_id" not in df.columns:
        raise KeyError(f"No track_id column in {file_path}")
    results = []
    for tid, g in df.groupby("track_id"):
        frames = len(g)
        avg_speed = g["speed"].mean(skipna=True)
        max_speed = g["speed"].max(skipna=True)
        avg_acc = np.nanmean(np.sqrt(g["ax"]**2 + g["ay"]**2))
        # approximate distance (sum of speeds * dt)
        dt = 1/25
        total_dist = (g["speed"] * dt).sum()
        results.append({
            "track_id": tid,
            "frames_seen": frames,
            "avg_speed_m_s": avg_speed,
            "max_speed_m_s": max_speed,
            "avg_acc_m_s2": avg_acc,
            "total_distance_m": total_dist
        })
    return pd.DataFrame(results)

def main():
    files = sorted(glob(os.path.join(SYNTH_DIR, "*.csv")))
    if not files:
        raise FileNotFoundError("No synthetic files found in " + SYNTH_DIR)
    all_summaries = [aggregate_one(f) for f in files]
    combined = pd.concat(all_summaries, ignore_index=True)
    combined.to_csv(OUT_PATH, index=False)
    print(f"✅ Wrote {len(combined)} synthetic summary rows to {OUT_PATH}")

if __name__ == "__main__":
    main()
