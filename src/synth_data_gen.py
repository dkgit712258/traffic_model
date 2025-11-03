# src/synth_from_summary.py
"""
Generate per-frame synthetic vehicle_features CSVs from an aggregated vehicle_summary.csv.
Outputs CSV files with columns:
    track_id, frame_id, cx, cy, vx, vy, speed, ax, ay, jerk, direction

Place as src/synth_from_summary.py and run:
    python src/synth_from_summary.py
"""

import os
import numpy as np
import pandas as pd

SEED_SUMMARY = "../output/vehicle_features_clean.csv"   # your aggregated file (sample posted)
OUT_DIR = "../output/synth_from_summary"
N_FILES = 8   # number of synthetic datasets to create (variation seeds)
FPS = 25      # assume 25 fps (used for dt)
RNG = np.random.default_rng(123)

os.makedirs(OUT_DIR, exist_ok=True)

def synth_trajectory_from_summary_row(row, fps=FPS, spontaneity=0.05):
    """
    row: a pandas Series with columns at least:
      - track_id
      - frames_seen (int)
      - avg_speed_m_s (float)
      - max_speed_m_s (float)
      - avg_acc_m_s2 (float)  (optional)
      - total_distance_m (optional)
    Returns: DataFrame with per-frame columns:
      track_id, frame_id, cx, cy, vx, vy, speed, ax, ay, jerk, direction
    Notes:
      - Positions cx, cy are normalized [0,1] image-plane coordinates (not real-world meters).
      - Speeds are in 'units/frame' consistent with normalized coordinates; we keep relative values.
    """
    # read inputs with safe defaults
    frames = int(row.get("frames_seen", 40))
    avg_speed = float(row.get("avg_speed_m_s", 0.5))
    max_speed = float(row.get("max_speed_m_s", max(0.01, avg_speed*1.5)))
    avg_acc = float(row.get("avg_acc_m_s2", 0.0))
    total_dist = float(row.get("total_distance_m", np.nan))

    # We will synthesize speed time-series centered on avg_speed, peaking near max_speed occasionally.
    t = np.arange(frames) / fps  # seconds per index
    # Base speed signal: sample from a smooth random process (low-pass noise)
    base = RNG.normal(loc=avg_speed, scale=max(0.08*max_speed, 0.02), size=frames)
    # Add a few random acceleration events to reach up to max_speed
    for _ in range(RNG.integers(0, 3)):
        start = int(RNG.integers(0, max(1, frames-4)))
        length = int(min(frames-start, max(3, int(frames*0.08))))
        peak = avg_speed + abs(RNG.normal(0.6*(max_speed-avg_speed), 0.2*max_speed))
        ramp = np.linspace(0, 1, length)
        base[start:start+length] += ramp * (peak - base[start:start+length])
    # Clip and smooth (simple moving average)
    base = np.clip(base, 0.0, max_speed*1.05)
    kernel = np.ones(3)/3.0
    smooth = np.convolve(base, kernel, mode="same")
    speeds = smooth

    # If total_distance is given, scale speeds magnitude to approximately match total distance
    if not np.isnan(total_dist) and total_dist > 0 and speeds.sum() > 0:
        # current total distance in m assuming speeds in m/s and fps frames; since frames*dt seconds total:
        dt = 1.0 / fps
        current_dist = (speeds * dt).sum()
        if current_dist > 0:
            scale = total_dist / current_dist
            speeds = speeds * scale
            # cap near max_speed
            speeds = np.clip(speeds, 0.0, max_speed * 1.05)

    # Choose a heading (angle) and small lateral oscillation to mimic lane drift/changes
    heading = RNG.uniform(-np.pi, np.pi)  # main heading for this trajectory
    lateral_noise_amp = spontaneity * 0.02  # small lateral shifts in normalized coords
    # Start position random but inside normalized frame margins
    cx = np.zeros(frames)
    cy = np.zeros(frames)
    cx[0] = RNG.uniform(0.05, 0.95)
    cy[0] = RNG.uniform(0.15, 0.85)

    # Convert speeds (m/s) to normalized px/frame units for cx/cy.
    # We don't have an absolute meter->pixel scale; we'll treat a normalized mapping:
    # choose a scale so trajectories remain within image bounds given speeds and frames.
    # Estimate a scale factor (units per meter -> normalized coord per meter).
    # Choose based on expected travel: desired fraction of image covered ~ 0.2-0.6
    desired_frac = RNG.uniform(0.2, 0.6)
    # approximate path length in same units as speeds: dist_m = sum(speeds)*dt
    dt = 1.0 / fps
    est_dist_m = (speeds * dt).sum() + 1e-9
    # scale_factor = desired_frac / est_dist_m
    scale_factor = desired_frac / est_dist_m if est_dist_m>0 else 1.0

    # Build positions by integrating velocities along heading, adding lateral wiggles
    vx = np.zeros(frames)
    vy = np.zeros(frames)
    for i in range(1, frames):
        s = speeds[i]
        # forward displacement in normalized coords
        dx = s * dt * scale_factor * np.cos(heading)
        dy = s * dt * scale_factor * np.sin(heading)
        # lateral small oscillation (simulate weaving / lane changes)
        lateral = lateral_noise_amp * np.sin(2 * np.pi * (i / max(1, frames/4)) + RNG.normal(0,0.5))
        # rotate lateral perpendicular to heading
        dx += lateral * np.cos(heading + np.pi/2)
        dy += lateral * np.sin(heading + np.pi/2)

        cx[i] = cx[i-1] + dx
        cy[i] = cy[i-1] + dy
        vx[i] = dx / dt
        vy[i] = dy / dt

        # occasionally make a lane-change: add a small directed shift over some frames
        if RNG.random() < 0.02:
            shift_len = int(max(3, min(10, frames//10)))
            shift_dir = RNG.choice([-1,1]) * 0.02 * RNG.uniform(0.8,1.5)
            for k in range(i, min(frames, i+shift_len)):
                cx[k] += (k-i+1)/shift_len * shift_dir

    # Clip positions inside frame region, if outwards, reflect back
    cx = np.clip(cx, 0.01, 0.99)
    cy = np.clip(cy, 0.01, 0.99)

    # Compute final vx, vy, speed, ax, ay, jerk, direction
    speed_from_v = np.sqrt(vx**2 + vy**2)
    # Replace any zeros with speeds converted via s*scale_factor as fallback
    speed_final = np.where(speed_from_v>0, speed_from_v, speeds * dt * scale_factor / dt)
    ax = np.zeros(frames)
    ay = np.zeros(frames)
    jerk = np.zeros(frames)
    for i in range(1, frames):
        ax[i] = (vx[i] - vx[i-1]) / dt
        ay[i] = (vy[i] - vy[i-1]) / dt
    for i in range(2, frames):
        prev_acc = np.sqrt(ax[i-1]**2 + ay[i-1]**2)
        curr_acc = np.sqrt(ax[i]**2 + ay[i]**2)
        jerk[i] = (curr_acc - prev_acc) / dt

    direction = np.degrees(np.arctan2(vy, vx))
    # Ensure types and fill NaNs
    df = pd.DataFrame({
        "track_id": int(row.get("track_id", RNG.integers(1000000))),
        "frame_id": np.arange(frames).astype(float),
        "cx": cx.astype(float),
        "cy": cy.astype(float),
        "vx": vx.astype(float),
        "vy": vy.astype(float),
        "speed": speed_final.astype(float),
        "ax": ax.astype(float),
        "ay": ay.astype(float),
        "jerk": jerk.astype(float),
        "direction": direction.astype(float)
    })
    return df

def generate_multiple_synth_from_summary(seed_summary_path=SEED_SUMMARY, out_dir=OUT_DIR, n_files=N_FILES):
    if not os.path.exists(seed_summary_path):
        raise FileNotFoundError(f"Seed summary not found: {seed_summary_path}")
    summary = pd.read_csv(seed_summary_path)
    if "track_id" not in summary.columns:
        raise KeyError("Seed summary must contain 'track_id' column")
    os.makedirs(out_dir, exist_ok=True)

    for file_idx in range(n_files):
        rows = []
        # Slightly randomize global spontaneity to create variations
        spontaneity = float(RNG.uniform(0.02, 0.12))
        for _, row in summary.iterrows():
            # small random perturbations to the aggregate stats to create variability
            r = row.copy()
            # perturb avg and max speeds a little
            if "avg_speed_m_s" in row.index:
                r["avg_speed_m_s"] = max(0.0, float(row["avg_speed_m_s"]) * RNG.normal(1.0, 0.08))
            if "max_speed_m_s" in row.index:
                r["max_speed_m_s"] = max(0.01, float(row["max_speed_m_s"]) * RNG.normal(1.0, 0.12))
            if "frames_seen" not in row.index or np.isnan(row["frames_seen"]):
                r["frames_seen"] = int(max(10, RNG.integers(20, 200)))
            # create trajectory from this single summary row
            traj = synth_trajectory_from_summary_row(r, fps=FPS, spontaneity=spontaneity)
            # offset track_id so files' ids don't collide (optional)
            traj["track_id"] = traj["track_id"].astype(int) + file_idx * 100000
            rows.append(traj)
        out_df = pd.concat(rows, ignore_index=True)
        # Reorder columns to match vehicle_features format you used earlier (cx,cy, speed etc.)
        cols = ["track_id","frame_id","cx","cy","vx","vy","speed","ax","ay","jerk","direction"]
        for c in cols:
            if c not in out_df.columns:
                out_df[c] = np.nan
        out_df = out_df[cols]
        out_path = os.path.join(out_dir, f"synth_summary_{file_idx:02d}.csv")
        out_df.to_csv(out_path, index=False)
        print("WROTE", out_path, "rows:", len(out_df))
    print("✅ Finished generating", n_files, "files in", out_dir)

if __name__ == "__main__":
    generate_multiple_synth_from_summary()
