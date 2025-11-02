import pandas as pd

INPUT = "../output/vehicle_features.csv"
OUTPUT = "../output/vehicle_features_clean.csv"
EXPECTED_COLS = 7  # frame,time_s,track_id,cx_px,cy_px,x_m,y_m,speed_m_s

cleaned_rows = []
bad_rows = []

with open(INPUT, "r") as f:
    header = f.readline().strip().split(",")
    for i, line in enumerate(f, 2):  # start at line 2 (after header)
        parts = line.strip().split(",")
        if len(parts) == EXPECTED_COLS:
            cleaned_rows.append(parts)
        else:
            bad_rows.append((i, len(parts), parts[:10]))

# Save cleaned file
df = pd.DataFrame(cleaned_rows, columns=header)
df.to_csv(OUTPUT, index=False)

print(f"✅ Cleaned CSV saved to {OUTPUT}")
print(f"⚠️ Skipped {len(bad_rows)} bad rows:")
for br in bad_rows[:5]:  # show first 5 bad rows
    print(f"Line {br[0]} had {br[1]} fields → {br[2]}")
