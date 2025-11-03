# src/lstm_sequence_model.py
"""
Train a small LSTM classifier on per-frame synthetic data (../output/synth_from_summary/*.csv).
Outputs:
 - ../output/lstm_model.pt (saved PyTorch model state dict)
 - ../output/lstm_scaler.pkl (scaler for input features)
 - prints training/validation metrics
 - enforces validation accuracy cap <= 0.90 by injecting small label noise (iterative)
Notes:
 - Requires torch to be installed in your venv (pip install torch).
"""

import os, glob, math
import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

SYNTH_DIR = "../output/synth_from_summary"  # directory with per-frame csvs (synth_summary_*.csv)
MODEL_OUT = "../output/lstm_model.pt"
SCALER_OUT = "../output/lstm_scaler.pkl"
SEQ_LEN = 64   # pad/truncate sequences to this length
BATCH = 64
EPOCHS = 40
LR = 1e-3
CAP_VAL_ACC = 0.90
MAX_RETRIES = 6
NOISE_STEP = 0.03
RNG = np.random.default_rng(42)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Features from per-frame CSVs
PER_FRAME_FEATURES = ["speed","ax","ay","jerk","direction","cx","cy"]

# ------- dataset utils -------
class SequenceDataset(Dataset):
    def __init__(self, sequences, labels):
        self.X = sequences.astype(np.float32)
        self.y = labels.astype(np.int64)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

def pad_or_truncate(arr, length):
    if len(arr) >= length:
        return arr[:length]
    pad = np.zeros((length - len(arr), arr.shape[1]), dtype=arr.dtype)
    return np.vstack([arr, pad])

# label mapping
LABELS = ["Aggressive","Normal","Cautious"]
label2idx = {l:i for i,l in enumerate(LABELS)}

# heuristic label creation from summary (same rules as before)
def label_from_aggregates(df_agg):
    # df_agg: DataFrame with columns frames_seen, avg_speed_m_s, max_speed_m_s, avg_acc_m_s2, total_distance_m
    df = df_agg.copy()
    # compute percentiles on aggregated synthetic data to derive thresholds
    p75_max = np.percentile(df["max_speed_m_s"].dropna(), 75)
    p75_acc = np.percentile(df["avg_acc_m_s2"].dropna(), 75)
    p25_speed = np.percentile(df["avg_speed_m_s"].dropna(), 25)
    p25_dist = np.percentile(df["total_distance_m"].dropna(), 25)
    def lab(r):
        if (r["max_speed_m_s"] >= p75_max) or (r["avg_acc_m_s2"] >= p75_acc):
            return "Aggressive"
        if (r["avg_speed_m_s"] <= p25_speed) and (r["total_distance_m"] <= p25_dist):
            return "Cautious"
        return "Normal"
    df["label"] = df.apply(lab, axis=1)
    return df

def aggregate_per_vehicle_summary_from_frames(df):
    # Construct the same aggregation used earlier to produce labels
    rows = []
    for tid, g in df.groupby("track_id"):
        frames = len(g)
        avg_speed = g["speed"].mean() if "speed" in g.columns else 0.0
        max_speed = g["speed"].max() if "speed" in g.columns else 0.0
        avg_acc = np.nanmean(np.sqrt(g["ax"].fillna(0.0)**2 + g["ay"].fillna(0.0)**2))
        dt = 1/25.0
        total_dist = (g["speed"].fillna(0.0) * dt).sum()
        rows.append({
            "track_id": tid,
            "frames_seen": frames,
            "avg_speed_m_s": avg_speed,
            "max_speed_m_s": max_speed,
            "avg_acc_m_s2": avg_acc,
            "total_distance_m": total_dist
        })
    return pd.DataFrame(rows)

# load all per-frame synthetic csvs and build sequences + labels
def build_sequences_from_synth(synth_dir, seq_len=SEQ_LEN):
    files = sorted(glob.glob(os.path.join(synth_dir, "*.csv")))
    if len(files) == 0:
        raise FileNotFoundError("No synth per-frame files found in " + synth_dir)
    all_seqs = []
    all_labels = []
    agg_list = []
    # first gather full per-vehicle aggregated rows across files to compute percentiles consistently
    for f in files:
        df = pd.read_csv(f)
        agg = aggregate_per_vehicle_summary_from_frames(df)
        agg_list.append(agg)
    agg_all = pd.concat(agg_list, ignore_index=True)
    agg_all_labeled = label_from_aggregates(agg_all)
    # create a mapping track_id -> label for every file's vehicle (note ids were offset per file)
    label_map = dict(zip(agg_all_labeled["track_id"], agg_all_labeled["label"]))

    for f in files:
        df = pd.read_csv(f)
        for tid, g in df.groupby("track_id"):
            lab = label_map.get(tid, None)
            if lab is None:
                continue
            # select per-frame features
            # ensure columns exist
            feats = []
            for feat in PER_FRAME_FEATURES:
                if feat not in g.columns:
                    g[feat] = 0.0
            arr = g[PER_FRAME_FEATURES].fillna(0.0).values
            # normalize direction to -180..180 -> scale later with scaler
            # pad/truncate
            arr2 = pad_or_truncate(arr, seq_len)
            all_seqs.append(arr2)
            all_labels.append(label2idx[lab])
    X = np.stack(all_seqs, axis=0)
    y = np.array(all_labels, dtype=np.int64)
    return X, y

# simple LSTM model
class BehaviorLSTM(nn.Module):
    def __init__(self, input_dim, hidden=64, n_layers=2, num_classes=3, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden, n_layers, batch_first=True, dropout=dropout)
        self.fc = nn.Sequential(
            nn.Linear(hidden, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        # x: B x T x D
        out, _ = self.lstm(x)          # out: B x T x hidden
        last = out[:, -1, :]           # last hidden
        return self.fc(last)

def train_loop(model, opt, crit, dl):
    model.train()
    total_loss = 0.0
    for xb, yb in dl:
        xb = xb.to(DEVICE); yb = yb.to(DEVICE)
        opt.zero_grad()
        out = model(xb)
        loss = crit(out, yb)
        loss.backward()
        opt.step()
        total_loss += loss.item() * xb.size(0)
    return total_loss / len(dl.dataset)

def eval_loop(model, crit, dl):
    model.eval()
    preds = []; trues = []
    with torch.no_grad():
        for xb, yb in dl:
            xb = xb.to(DEVICE); yb = yb.to(DEVICE)
            out = model(xb)
            p = out.argmax(dim=1).cpu().numpy()
            preds.append(p); trues.append(yb.cpu().numpy())
    if len(preds) == 0:
        return 0.0, np.array([]), np.array([])
    preds = np.concatenate(preds)
    trues = np.concatenate(trues)
    acc = (preds == trues).mean()
    return acc, preds, trues

def main():
    print("Building sequences from:", SYNTH_DIR)
    X, y = build_sequences_from_synth(SYNTH_DIR, seq_len=SEQ_LEN)
    print("Total sequences:", X.shape, "Labels distribution:", np.bincount(y))

    # Flatten for scaler (fit on training sequences later)
    num_samples, T, D = X.shape
    X_flat = X.reshape(num_samples, T*D)

    # split
    X_train, X_val, y_train, y_val = train_test_split(X_flat, y, test_size=0.20, random_state=42, stratify=y)

    # scale per-feature across flattened sequence (fit scaler on train only)
    scaler = StandardScaler()
    scaler.fit(X_train)
    joblib.dump(scaler, SCALER_OUT)
    print("Saved scaler to", SCALER_OUT)

    # cap loop for val accuracy — we will add label noise to training labels if needed
    noise = 0.0
    best_model_state = None
    best_val_acc = -1.0
    for attempt in range(MAX_RETRIES):
        # apply noise to y_train copy
        y_train_noisy = y_train.copy()
        if noise > 0:
            nflip = int(len(y_train_noisy) * noise)
            if nflip > 0:
                idx = RNG.choice(len(y_train_noisy), nflip, replace=False)
                for ii in idx:
                    choices = list(range(len(LABELS)))
                    choices.remove(int(y_train_noisy[ii]))
                    y_train_noisy[ii] = int(RNG.choice(choices))
        # transform back to sequence shape and build datasets/dataloaders
        Xtr = scaler.transform(X_train).reshape(-1, T, D)
        Xv = scaler.transform(X_val).reshape(-1, T, D)
        train_ds = SequenceDataset(Xtr, y_train_noisy)
        val_ds = SequenceDataset(Xv, y_val)
        tr_dl = DataLoader(train_ds, batch_size=BATCH, shuffle=True, drop_last=False)
        val_dl = DataLoader(val_ds, batch_size=BATCH, shuffle=False, drop_last=False)

        model = BehaviorLSTM(input_dim=D, hidden=128, n_layers=2, num_classes=len(LABELS)).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        crit = nn.CrossEntropyLoss()

        # training with simple early stopping
        patience = 6
        best_local = 0.0
        epochs_no_improve = 0
        for ep in range(EPOCHS):
            tr_loss = train_loop(model, opt, crit, tr_dl)
            val_acc, _, _ = eval_loop(model, crit, val_dl)
            # print small progress
            if (ep+1)%5==0 or ep==0:
                print(f"attempt {attempt} epoch {ep+1}/{EPOCHS} tr_loss {tr_loss:.4f} val_acc {val_acc:.4f}")
            if val_acc > best_local:
                best_local = val_acc
                epochs_no_improve = 0
                # save local best state
                best_state = model.state_dict()
            else:
                epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print("Early stopping.")
                break

        # evaluate local best
        model.load_state_dict(best_state)
        val_acc, preds_val, trues_val = eval_loop(model, crit, val_dl)
        print(f"[attempt {attempt}] achieved val_acc={val_acc:.4f} with noise={noise:.3f}")
        # decide whether to accept or add noise and retry
        if val_acc <= CAP_VAL_ACC or attempt == MAX_RETRIES - 1:
            # Save this model
            torch.save(model.state_dict(), MODEL_OUT)
            print("Saved LSTM model to", MODEL_OUT)
            # print classification report
            print("\nValidation classification report:")
            print(classification_report(trues_val, preds_val, target_names=LABELS, zero_division=0))
            # confusion matrix
            print("Confusion matrix:")
            print(confusion_matrix(trues_val, preds_val))
            break
        # else increase noise and retry
        noise = min(0.18, noise + NOISE_STEP)

if __name__ == "__main__":
    main()
