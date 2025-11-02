# import pandas as pd
# import numpy as np
# import os

# INPUT_CSV = "../output/intermediate.csv"
# OUTPUT_CSV = "../output/driver_behavior.csv"

# def compute_behavior_metrics(df):
#     results = []
#     for tid, group in df.groupby("track_id"):
#         group = group.sort_values("frame_id").reset_index(drop=True)

#         # --- Lane changes (based on direction swings) ---
#         directions = group["direction"].dropna().values
#         lane_changes = 0
#         if len(directions) > 1:
#             for i in range(1, len(directions)):
#                 if abs(directions[i] - directions[i-1]) > 45:  # threshold for sharp turn
#                     lane_changes += 1

#         # --- Path straightness ---
#         if len(group) > 1:
#             start = group.iloc[0][["cx", "cy"]].values
#             end = group.iloc[-1][["cx", "cy"]].values
#             direct_dist = np.linalg.norm(end - start)
#             traveled_dist = np.sum(
#                 np.linalg.norm(group[["cx", "cy"]].diff().dropna().values, axis=1)
#             )
#             straightness = direct_dist / traveled_dist if traveled_dist > 0 else 1
#         else:
#             straightness = 1

#         # --- Stop ratio ---
#         speeds = group["speed"].dropna().values
#         stop_ratio = np.mean(speeds < 0.5) if len(speeds) > 0 else 0  # % of frames with ~0 speed

#         # --- Jerk stats ---
#         jerks = group["jerk"].dropna().values
#         avg_jerk = np.mean(np.abs(jerks)) if len(jerks) > 0 else 0
#         max_jerk = np.max(np.abs(jerks)) if len(jerks) > 0 else 0

#         results.append({
#             "track_id": tid,
#             "lane_changes": lane_changes,
#             "straightness": straightness,
#             "stop_ratio": stop_ratio,
#             "avg_speed": np.mean(speeds) if len(speeds) > 0 else 0,
#             "max_speed": np.max(speeds) if len(speeds) > 0 else 0,
#             "avg_jerk": avg_jerk,
#             "max_jerk": max_jerk
#         })

#     return pd.DataFrame(results)


# if __name__ == "__main__":
#     if not os.path.exists(INPUT_CSV):
#         print(f"❌ Input file {INPUT_CSV} not found. Run feature_extraction.py first.")
#         exit(1)

#     df = pd.read_csv(INPUT_CSV)
#     results = compute_behavior_metrics(df)
#     os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
#     results.to_csv(OUTPUT_CSV, index=False)

#     print(f"✅ Driver behavior metrics saved to {OUTPUT_CSV}")
#     print(results.head())


import pandas as pd
import numpy as np
import os

INPUT_CSV = "../output/intermediate.csv"
OUTPUT_CSV = "../output/driver_behavior.csv"

def compute_behavior_metrics(df):
    results = []

    # ensure proper sorting and column existence
    required_cols = {"frame", "track_id", "x_m", "y_m", "speed_m_s", "acc_m_s2", "dir_deg"}
    missing = required_cols - set(df.columns)
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    for tid, group in df.groupby("track_id"):
        group = group.sort_values("frame").reset_index(drop=True)

        # --- Lane changes (based on direction swings) ---
        directions = group["dir_deg"].dropna().values
        lane_changes = 0
        if len(directions) > 1:
            for i in range(1, len(directions)):
                if abs(directions[i] - directions[i-1]) > 45:  # threshold for sharp turn
                    lane_changes += 1

        # --- Path straightness ---
        if len(group) > 1:
            start = group.iloc[0][["x_m", "y_m"]].values
            end = group.iloc[-1][["x_m", "y_m"]].values
            direct_dist = np.linalg.norm(end - start)
            traveled_dist = np.sum(
                np.linalg.norm(group[["x_m", "y_m"]].diff().dropna().values, axis=1)
            )
            straightness = direct_dist / traveled_dist if traveled_dist > 0 else 1
        else:
            straightness = 1

        # --- Stop ratio ---
        speeds = group["speed_m_s"].dropna().values
        stop_ratio = np.mean(speeds < 0.5) if len(speeds) > 0 else 0  # % of frames with ~0 speed

        # --- Jerk stats ---
        jerks = group["acc_m_s2"].dropna().values
        avg_jerk = np.mean(np.abs(jerks)) if len(jerks) > 0 else 0
        max_jerk = np.max(np.abs(jerks)) if len(jerks) > 0 else 0

        results.append({
            "track_id": tid,
            "lane_changes": lane_changes,
            "straightness": straightness,
            "stop_ratio": stop_ratio,
            "avg_speed_m_s": np.mean(speeds) if len(speeds) > 0 else 0,
            "max_speed_m_s": np.max(speeds) if len(speeds) > 0 else 0,
            "avg_jerk": avg_jerk,
            "max_jerk": max_jerk,
            "frames_seen": len(group)
        })

    return pd.DataFrame(results)


if __name__ == "__main__":
    if not os.path.exists(INPUT_CSV):
        print(f"❌ Input file {INPUT_CSV} not found. Run feature_extraction.py first.")
        exit(1)

    df = pd.read_csv(INPUT_CSV)
    print(f"✅ Loaded {len(df)} rows from {INPUT_CSV}")

    # Optional: quick sanity check for NaNs / missing values
    missing_perc = df.isna().mean() * 100
    print("\nMissing value percentage per column:\n", missing_perc)

    # If too many missing in key columns, ask user before cleaning
    if (missing_perc[["speed_m_s", "acc_m_s2", "dir_deg"]] > 50).any():
        print("\n⚠️ Warning: More than 50% missing in some numeric columns.")
        print("Please confirm cleaning before continuing.")
    else:
        results = compute_behavior_metrics(df)
        os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
        results.to_csv(OUTPUT_CSV, index=False)

        print(f"\n✅ Driver behavior metrics saved to {OUTPUT_CSV}")
        print(results.head())
