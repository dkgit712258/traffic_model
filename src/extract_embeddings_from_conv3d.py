# src/extract_embeddings_from_conv3d.py
"""
Extract per-track embeddings using the saved conv3d predictor as encoder.
Input: ../output/conv3d_predictor.pt and per-frame data (../output/intermediate.csv or synth files)
Output: ../output/vehicle_embeddings.csv
"""
import os, glob, numpy as np, pandas as pd
import torch
import torch.nn as nn

CONV_MODEL_PATH = "../output/conv3d_predictor.pt"
INTERMEDIATE = "../output/intermediate.csv"
SYNTH_DIR = "../output/synth_from_summary"
OUT_EMB = "../output/vehicle_embeddings.csv"
FPS = 25.0
SEQ_LEN = 32
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_per_frame():
    if os.path.exists(INTERMEDIATE):
        df = pd.read_csv(INTERMEDIATE)
        if "time_s" not in df.columns:
            if "frame" in df.columns:
                df["time_s"] = df["frame"] / FPS
        return df
    files = sorted(glob.glob(os.path.join(SYNTH_DIR, "*.csv")))
    if not files:
        raise FileNotFoundError("No intermediate.csv or synth per-frame CSVs found.")
    parts = [pd.read_csv(f) for f in files]
    df = pd.concat(parts, ignore_index=True)
    if "frame_id" in df.columns and "time_s" not in df.columns:
        df["time_s"] = df["frame_id"] / FPS
    return df

# Local simplified encoder: create same Conv3D encoder structure and load weights
class SmallEncoder(nn.Module):
    def __init__(self, model_state, T, H, W):
        super().__init__()
        # replicate minimal encoder from conv3d_predictor
        self.enc = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=(2,3,3), padding=(0,1,1)), nn.ReLU(),
            nn.Conv3d(16, 32, kernel_size=(2,3,3), padding=(0,1,1)), nn.ReLU(),
            nn.Conv3d(32, 64, kernel_size=(1,3,3), padding=(0,1,1)), nn.ReLU(),
        )
        self._dummy = nn.AdaptiveAvgPool3d((1,1,1))
        # Attempt to load parameters into encoder part only
        try:
            self.enc.load_state_dict({k.replace("enc.", ""): v for k,v in model_state.items() if k.startswith("enc.")}, strict=False)
        except Exception:
            # fallback: try full state
            try:
                self.load_state_dict(model_state, strict=False)
            except Exception:
                pass
    def forward(self, x):
        x = x.unsqueeze(1)  # B x 1 x T x H x W
        f = self.enc(x)     # B x C x t x h x w
        pooled = self._dummy(f).reshape(f.shape[0], -1)
        return pooled

def pad_or_truncate(arr, length):
    if arr.shape[0] >= length:
        return arr[:length]
    padshape = (length - arr.shape[0], arr.shape[1], arr.shape[2]) if arr.ndim==3 else (length - arr.shape[0],)
    pad = np.zeros((length - arr.shape[0], arr.shape[1], arr.shape[2]), dtype=arr.dtype) if arr.ndim==3 else np.zeros(padshape, dtype=arr.dtype)
    return np.vstack([arr, pad])

def main():
    if not os.path.exists(CONV_MODEL_PATH):
        raise FileNotFoundError(CONV_MODEL_PATH + " not found. Train conv3d_predictor.py first.")
    conv_state = torch.load(CONV_MODEL_PATH, map_location="cpu")
    model_state = conv_state.get("model_state", conv_state)
    H = int(conv_state.get("H", 3)); W = int(conv_state.get("W", 5)); T = int(conv_state.get("T", 4))
    encoder = SmallEncoder(model_state, T, H, W).to(DEVICE).eval()
    perframe = load_per_frame()
    rows = []
    for tid, g in perframe.groupby("track_id"):
        g = g.sort_values("time_s").reset_index(drop=True)
        # build per-frame grids by tiling speed into HxW (quick method)
        frames = []
        for _, r in g.iterrows():
            speed = r.get("speed_m_s", r.get("speed", 0.0))
            grid = np.full((H, W), float(speed), dtype=np.float32)
            frames.append(grid)
        if len(frames) == 0:
            continue
        seq = np.stack(frames, axis=0)
        seq = pad_or_truncate(seq, SEQ_LEN)
        x = torch.tensor(seq[np.newaxis,:,:,:], dtype=torch.float32).to(DEVICE)
        with torch.no_grad():
            emb = encoder(x).cpu().numpy().reshape(-1)
        row = {"track_id": int(tid), "frames_seen": int(len(g))}
        # include aggregate features if present
        row["avg_speed_m_s"] = float(g.get("speed_m_s", g.get("speed", 0.0)).mean() if ("speed_m_s" in g.columns or "speed" in g.columns) else 0.0)
        for i in range(len(emb)):
            row[f"emb_{i}"] = float(emb[i])
        rows.append(row)
    out = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT_EMB), exist_ok=True)
    out.to_csv(OUT_EMB, index=False)
    print("Saved embeddings:", OUT_EMB, "rows:", len(out))

if __name__ == "__main__":
    main()
