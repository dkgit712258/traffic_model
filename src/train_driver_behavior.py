# src/train_driver_behavior.py
import os, math, time, numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import f1_score, accuracy_score, classification_report
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from driver_behavior_dataset import build_sequences
from driver_behavior_model import BehaviorLSTM, save_model

# -------- Config ----------
INTERMEDIATE = "../output/intermediate.csv"
OUT_MODEL = "../output/behavior_lstm.pt"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

WINDOW = 32
STRIDE = 8
BATCH_SIZE = 64
EPOCHS = 30
LR = 1e-3
HIDDEN = 128
N_LAYERS = 2
DROPOUT = 0.3

# ------------- Dataset wrapper -------------
class SequenceDataset(Dataset):
    def __init__(self, X_list, y_list, scaler:RobustScaler=None):
        self.X = np.stack(X_list).astype(np.float32)  # N x T x F
        self.y = np.array(y_list).astype(np.int64)
        self.N, self.T, self.F = self.X.shape
        self.scaler = scaler
        if scaler is not None:
            # flatten per-time features to scale across all time and features jointly
            flat = self.X.reshape(-1, self.F)
            flat = scaler.transform(flat)
            self.X = flat.reshape(self.N, self.T, self.F)

    def __len__(self): return len(self.y)
    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

# ------------- helpers -------------
def collate_fn(batch):
    Xs = torch.tensor(np.stack([b[0] for b in batch]), dtype=torch.float32)
    ys = torch.tensor([b[1] for b in batch], dtype=torch.long)
    return Xs, ys

# ------------- main -------------
def main():
    print("Building sequences...")
    X_list, y_list, track_ids, frame_idxs = build_sequences(INTERMEDIATE, window=WINDOW, stride=STRIDE, label_mode="heuristic")
    print("Total windows:", len(X_list))
    if len(X_list) == 0:
        raise RuntimeError("No training windows created. Check intermediate.csv or adjust WINDOW/STRIDE/MIN_FRAMES.")
    # train/val split (time-based would be ideal; here random split but could split by track_id/time)
    X_train, X_val, y_train, y_val = train_test_split(X_list, y_list, test_size=0.2, random_state=42, stratify=y_list)
    # scaler fit on training flattened frames
    flat = np.concatenate([x.reshape(-1, x.shape[-1]) for x in X_train], axis=0)
    scaler = RobustScaler().fit(flat)
    train_ds = SequenceDataset(X_train, y_train, scaler=scaler)
    val_ds = SequenceDataset(X_val, y_val, scaler=scaler)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

    feat_dim = train_ds.F
    print("Feat dim:", feat_dim, "Train windows:", len(train_ds), "Val windows:", len(val_ds))

    model = BehaviorLSTM(feat_dim, hidden=HIDDEN, n_layers=N_LAYERS, num_classes=2, dropout=DROPOUT).to(DEVICE)
    # class weights to handle imbalance
    from collections import Counter
    cnt = Counter(y_train)
    total = sum(cnt.values())
    w0 = total / (2 * cnt.get(0,1))
    w1 = total / (2 * cnt.get(1,1))
    class_weights = torch.tensor([w0, w1], dtype=torch.float32, device=DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    opt = optim.Adam(model.parameters(), lr=LR)

    best_f1 = -1.0
    for epoch in range(1, EPOCHS+1):
        model.train()
        epoch_loss = 0.0
        for Xb, yb in train_loader:
            Xb = Xb.to(DEVICE); yb = yb.to(DEVICE)
            logits = model(Xb)
            loss = criterion(logits, yb)
            opt.zero_grad(); loss.backward(); opt.step()
            epoch_loss += float(loss.item()) * Xb.size(0)
        epoch_loss /= len(train_ds)

        # validation
        model.eval()
        y_true, y_pred = [], []
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb = Xb.to(DEVICE)
                logits = model(Xb)
                preds = torch.argmax(logits, dim=1).cpu().numpy()
                y_pred.extend(preds.tolist())
                y_true.extend(yb.numpy().tolist())
        f1 = f1_score(y_true, y_pred, zero_division=0)
        acc = accuracy_score(y_true, y_pred)
        print(f"Epoch {epoch} loss={epoch_loss:.4f} val_f1={f1:.4f} acc={acc:.4f}")
        # save best
        if f1 > best_f1:
            best_f1 = f1
            # save model + scaler
            save_model(OUT_MODEL, model, scaler=scaler, feat_cols=None)  # feat_cols not used for seq-only
            print("Saved best model ->", OUT_MODEL)
    print("Training done. Best val F1:", best_f1)

if __name__ == "__main__":
    main()
