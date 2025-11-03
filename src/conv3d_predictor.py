# src/conv3d_predictor.py
"""
Patched Conv3D predictor training (robust to small optical CSVs).
- Uses ../output/optical_flow_aggregated.csv (fallback: ../output/joined_flow_vehicle_windows.csv)
- If too few rows, auto-augment by repeating with small noise.
- If per-cell grid columns missing, falls back to tiling a global 'mean_mag' into a small grid.
Saves: ../output/conv3d_predictor.pt
"""
import os, math, numpy as np, pandas as pd
import torch, torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ---------- CONFIG ----------
OPT_AGG = "../output/optical_flow_aggregated.csv"
JOINED_FALLBACK = "../output/joined_flow_vehicle_windows.csv"
OUT_MODEL = "../output/conv3d_predictor.pt"

GRID_ROWS_FALLBACK = 3
GRID_COLS_FALLBACK = 5
T_HISTORY = 4          # temporal history length (reduce to 1-2 if very little data)
MIN_ROWS_REQUIRED = 16 # minimum number rows for training; augmentation will create at least this many
BATCH = 8
EPOCHS = 20
LR = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42

np.random.seed(SEED)
torch.manual_seed(SEED)

# ---------- utilities ----------
def load_optical_csv(path=OPT_AGG):
    if os.path.exists(path):
        df = pd.read_csv(path)
        print("Loaded optical CSV:", path, "rows:", len(df))
        return df
    if os.path.exists(JOINED_FALLBACK):
        df = pd.read_csv(JOINED_FALLBACK)
        print("Optical CSV not found; fallback to joined file:", JOINED_FALLBACK, "rows:", len(df))
        return df
    raise FileNotFoundError("Neither optical_flow_aggregated.csv nor joined_flow_vehicle_windows.csv found in ../output/")

def detect_grid_info(df):
    # detect keys like r0_c0_mean_mag
    cell_keys = [c for c in df.columns if c.startswith("r") and "_c" in c and c.endswith("_mean_mag")]
    if not cell_keys:
        return 0, 0, []
    rows = set(); cols = set()
    for k in cell_keys:
        try:
            p = k.split("_")
            r = int(p[0][1:]); c = int(p[1][1:])
            rows.add(r); cols.add(c)
        except:
            continue
    return (max(rows)+1 if rows else 0, max(cols)+1 if cols else 0, sorted(cell_keys))

def extract_grid_from_row_generic(row, grid_rows, grid_cols, cell_keys):
    grid = np.zeros((grid_rows, grid_cols), dtype=float)
    if len(cell_keys) == 0:
        val = float(row.get("mean_mag", row.get("vehicle_count", 0.0)))
        grid[:] = val
        return grid
    for ry in range(grid_rows):
        for rx in range(grid_cols):
            key = f"r{ry}_c{rx}_mean_mag"
            grid[ry, rx] = float(row.get(key, row.get("mean_mag", 0.0)))
    return grid

def build_sequences(df, t_hist=T_HISTORY):
    # build grids list
    grid_rows, grid_cols, cell_keys = detect_grid_info(df)
    if grid_rows == 0 or grid_cols == 0:
        # fallback to tiled global grid
        grid_rows = GRID_ROWS_FALLBACK; grid_cols = GRID_COLS_FALLBACK
        cell_keys = []
    grids = []
    for i in range(len(df)):
        grid = extract_grid_from_row_generic(df.iloc[i], grid_rows, grid_cols, cell_keys)
        grids.append(grid)
    if len(grids) == 0:
        return None, None, None, grid_rows, grid_cols
    grids = np.stack(grids, axis=0).astype(np.float32)  # (N, H, W)
    counts = df["vehicle_count"].values if "vehicle_count" in df.columns else None
    X = []; y_grid = []; y_count = []
    for i in range(t_hist, len(grids)-1):
        hist = grids[i-t_hist:i]         # (t_hist, H, W)
        target = grids[i]                # next window's grid
        X.append(hist)
        y_grid.append(target)
        if counts is not None:
            y_count.append(counts[i])
    if len(X) == 0:
        return None, None, None, grid_rows, grid_cols
    X = np.stack(X).astype(np.float32)         # (N, T, H, W)
    y_grid = np.stack(y_grid).astype(np.float32)  # (N, H, W)
    y_count = np.array(y_count, dtype=np.float32) if counts is not None else None
    return X, y_grid, y_count, grid_rows, grid_cols

# ---------- dataset and model ----------
class GridSeqDataset(Dataset):
    def __init__(self, X, y_grid, y_count=None):
        self.X = X; self.y_grid = y_grid; self.y_count = y_count
    def __len__(self): return len(self.X)
    def __getitem__(self, idx):
        if self.y_count is None:
            return self.X[idx], self.y_grid[idx]
        return self.X[idx], self.y_grid[idx], self.y_count[idx]

class Conv3DPredictor(nn.Module):
    def __init__(self, t_hist, H, W, use_count=True):
        super().__init__()
        self.use_count = use_count
        self.enc = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=(2,3,3), padding=(0,1,1)), nn.ReLU(),
            nn.Conv3d(16, 32, kernel_size=(2,3,3), padding=(0,1,1)), nn.ReLU(),
            nn.Conv3d(32, 64, kernel_size=(1,3,3), padding=(0,1,1)), nn.ReLU(),
        )
        self.pool = nn.AdaptiveAvgPool3d((1, H, W))
        self.decoder = nn.Sequential(
            nn.Conv3d(64, 32, 1), nn.ReLU(),
            nn.Conv3d(32, 16, 1), nn.ReLU(),
            nn.Conv3d(16, 1, 1)
        )
        if use_count:
            self.count_head = nn.Sequential(
                nn.AdaptiveAvgPool3d(1),
                nn.Flatten(),
                nn.Linear(64, 32),
                nn.ReLU(),
                nn.Linear(32, 1)
            )
    def forward(self, x):
        x = x.unsqueeze(1)  # B x 1 x T x H x W
        f = self.enc(x)
        d = self.pool(f)
        # decoder expects shape B x C x 1 x H x W -> produce map of same HxW
        out_map = self.decoder(d).squeeze(1).squeeze(1)
        if self.use_count:
            cnt = self.count_head(f).squeeze(-1).view(x.shape[0])
            return out_map, cnt
        return out_map, None

# ---------- training ----------
def auto_augment_df(df, min_rows):
    n = len(df)
    if n >= min_rows:
        return df
    times = int((min_rows // max(1, n)) + 2)
    parts = []
    grid_cols = [c for c in df.columns if c.startswith("r") and "_c" in c and c.endswith("_mean_mag")]
    for i in range(times):
        part = df.copy()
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
    aug = pd.concat(parts, ignore_index=True)
    # ensure monotonic times if present
    if "start_time_s" in aug.columns and "end_time_s" in aug.columns:
        dt = max(1.0, float((aug["end_time_s"] - aug["start_time_s"]).median()))
        aug["start_time_s"] = [i * dt for i in range(len(aug))]
        aug["end_time_s"] = [i * dt + dt for i in range(len(aug))]
    return aug.iloc[:min_rows].reset_index(drop=True)

def train():
    df = load_optical_csv(OPT_AGG)
    # if file too small, try fallback augmented file or auto-augment
    if len(df) < max(MIN_ROWS_REQUIRED, T_HISTORY + 2):
        print(f"Optical data has {len(df)} rows < required threshold; attempting to auto-augment to {MIN_ROWS_REQUIRED} rows.")
        # try augmented file if exists
        aug_path = OPT_AGG.replace(".csv", "_augmented.csv")
        if os.path.exists(aug_path):
            print("Found augmented file:", aug_path, "loading it.")
            df = pd.read_csv(aug_path)
        else:
            df = auto_augment_df(df, max(MIN_ROWS_REQUIRED, T_HISTORY + 3))
            print("Auto-augmentation produced rows:", len(df))
    # build sequences
    X, y_grid, y_count, H, W = build_sequences(df, t_hist=T_HISTORY)
    if X is None:
        raise RuntimeError("No training sequences found even after augmentation. Check your optical CSV.")
    print("Built sequences:", X.shape, "-> map target shape:", y_grid.shape, "count targets:", None if y_count is None else y_count.shape)
    N, T, H, W = X.shape
    # simple normalization per-feature flatten
    scaler = StandardScaler()
    X_flat = X.reshape(N, -1)
    try:
        X_flat = scaler.fit_transform(X_flat)
    except Exception:
        # fallback to simple division by max
        X_flat = X_flat / (np.abs(X_flat).max() + 1e-6)
    X = X_flat.reshape(N, T, H, W)
    y_flat = y_grid.reshape(N, -1)
    try:
        y_flat = scaler.transform(y_flat)
    except Exception:
        y_flat = y_flat / (np.abs(y_flat).max() + 1e-6)
    y_grid = y_flat.reshape(N, H, W)
    # splits
    X_tr, X_val, yg_tr, yg_val = train_test_split(X, y_grid, test_size=0.15, random_state=SEED)
    if y_count is not None:
        yc_tr, yc_val = train_test_split(y_count, test_size=0.15, random_state=SEED)
    else:
        yc_tr = yc_val = None
    tr_ds = GridSeqDataset(X_tr, yg_tr, yc_tr)
    val_ds = GridSeqDataset(X_val, yg_val, yc_val)
    tr_dl = DataLoader(tr_ds, batch_size=BATCH, shuffle=True)
    val_dl = DataLoader(val_ds, batch_size=BATCH, shuffle=False)
    model = Conv3DPredictor(T_HISTORY, H, W, use_count=(y_count is not None)).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    lmap = nn.MSELoss()
    lcount = nn.MSELoss() if y_count is not None else None
    for ep in range(1, EPOCHS+1):
        model.train()
        total_loss = 0.0
        for batch in tr_dl:
            if y_count is not None:
                xb, ygm, ycn = batch
                ycn = ycn.to(DEVICE)
            else:
                xb, ygm = batch
                ycn = None
            xb = xb.to(DEVICE); ygm = ygm.to(DEVICE)
            opt.zero_grad()
            pred_map, pred_cnt = model(xb)
            loss = lmap(pred_map, ygm)
            if ycn is not None:
                loss = loss + 0.1 * lcount(pred_cnt, ycn)
            loss.backward(); opt.step()
            total_loss += loss.item() * xb.size(0)
        train_loss = total_loss / max(1, len(tr_ds))
        # validation
        model.eval()
        with torch.no_grad():
            vloss_sum = 0.0
            for batch in val_dl:
                if y_count is not None:
                    xb, ygm, ycn = batch
                    ycn = ycn.to(DEVICE)
                else:
                    xb, ygm = batch
                    ycn = None
                xb = xb.to(DEVICE); ygm = ygm.to(DEVICE)
                pm, pc = model(xb)
                lossv = lmap(pm, ygm)
                if ycn is not None:
                    lossv = lossv + 0.1 * lcount(pc, ycn)
                vloss_sum += lossv.item() * xb.size(0)
            val_loss = vloss_sum / max(1, len(val_ds))
        print(f"Epoch {ep}/{EPOCHS} train_loss={train_loss:.6f} val_loss={val_loss:.6f}")
    # save model and scaler info
    os.makedirs(os.path.dirname(OUT_MODEL), exist_ok=True)
    torch.save({
        "model_state": model.state_dict(),
        "scaler_mean": getattr(scaler, "mean_", None),
        "scaler_scale": getattr(scaler, "scale_", None),
        "H": H, "W": W, "T": T
    }, OUT_MODEL)
    print("Saved model:", OUT_MODEL)

if __name__ == "__main__":
    train()
