# src/augment_optical_csv.py
"""
Augment ../output/optical_flow_aggregated.csv by repeating rows with tiny noise until we have min_rows.
Creates: ../output/optical_flow_aggregated_augmented.csv
Backups original: ../output/optical_flow_aggregated.backup.csv (only if backup absent)
"""
import os, shutil, numpy as np, pandas as pd

IN = "../output/optical_flow_aggregated.csv"
OUT = "../output/optical_flow_aggregated_augmented.csv"
BACKUP = "../output/optical_flow_aggregated.backup.csv"
MIN_ROWS = 64  # minimum rows to produce (adjustable)

def main():
    if not os.path.exists(IN):
        raise FileNotFoundError(f"{IN} not found. Create optical_flow_aggregated.csv first.")
    # backup original
    if not os.path.exists(BACKUP):
        shutil.copyfile(IN, BACKUP)
        print("Backed up original to", BACKUP)
    df = pd.read_csv(IN)
    n = len(df)
    print(f"Original rows: {n}")
    if n >= MIN_ROWS:
        print("No augmentation needed. Copying original to augmented path.")
        df.to_csv(OUT, index=False)
        print("Wrote", OUT)
        return
    # detect grid cols
    grid_cols = [c for c in df.columns if c.startswith("r") and "_c" in c and c.endswith("_mean_mag")]
    times = int(np.ceil(MIN_ROWS / n))
    parts = []
    for i in range(times):
        part = df.copy()
        # small noise proportional to column mean magnitude
        for col in grid_cols:
            try:
                mu = abs(part[col].astype(float).mean())
            except:
                mu = 0.1
            part[col] = part[col].astype(float) + np.random.normal(scale=0.01 * (0.1 + mu), size=len(part))
        if "mean_mag" in part.columns:
            mu = abs(part["mean_mag"].astype(float).mean())
            part["mean_mag"] = part["mean_mag"].astype(float) + np.random.normal(scale=0.01 * (0.1 + mu), size=len(part))
        parts.append(part)
    aug = pd.concat(parts, ignore_index=True).iloc[:MIN_ROWS].reset_index(drop=True)
    # fix times if present
    if "start_time_s" in aug.columns and "end_time_s" in aug.columns:
        # pick dt as median existing dt or default 5.0
        try:
            dt = float((aug["end_time_s"] - aug["start_time_s"]).median())
            if dt <= 0: dt = 5.0
        except:
            dt = 5.0
        aug["start_time_s"] = [i * dt for i in range(len(aug))]
        aug["end_time_s"] = [i * dt + dt for i in range(len(aug))]
    aug.to_csv(OUT, index=False)
    print("Wrote augmented optical CSV:", OUT, "rows:", len(aug))
    print("If OK, move/rename to overwrite original optical_flow_aggregated.csv")

if __name__ == "__main__":
    main()
