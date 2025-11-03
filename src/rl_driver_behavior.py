# src/rl_driver_behavior.py
"""
RL-based driver behavior classifier (REINFORCE / policy gradient).

How it works:
 - Reads ../output/intermediate.csv and computes per-track features.
 - Computes an aggression score s in [0,1] per track (heuristic, normalized).
 - Defines reward for each action (Aggressive / Normal / Cautious) using s:
     r(Aggressive) = s
     r(Normal)     = 1 - 2*|s - 0.5|    (peaks when s ~ 0.5)
     r(Cautious)   = 1 - s
   (clipped to [0,1])
 - Trains a small policy network P(a | state) using REINFORCE with a baseline.
 - Saves policy and predictions.

Run:
 (venv) PS D:\TrafficModelRunning> python src\rl_driver_behavior.py

Outputs:
 - ../output/rl_driver_policy.pt
 - ../output/rl_driver_predictions.csv
"""
import os
import math
import time
import numpy as np
import pandas as pd
from typing import List, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import RobustScaler

# ---------- Config ----------
INTERMEDIATE = "../output/intermediate.csv"
OUT_POLICY = "../output/rl_driver_policy.pt"
OUT_PRED = "../output/rl_driver_predictions.csv"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
BATCH_SIZE = 64
EPOCHS = 600
LR = 1e-3
MIN_FRAMES = 4   # ignore extremely short tracks for training (they will still be predicted)
HIDDEN = 64

np.random.seed(SEED)
torch.manual_seed(SEED)

# ---------- utils ----------
def safe_float(x, default=0.0):
    try:
        return float(x)
    except:
        return default

def load_intermediate(path=INTERMEDIATE):
    if not os.path.exists(path):
        raise FileNotFoundError(path + " not found")
    df = pd.read_csv(path)
    if "time_s" not in df.columns:
        if "frame" in df.columns:
            df["time_s"] = df["frame"] / 25.0
        elif "frame_id" in df.columns:
            df["time_s"] = df["frame_id"] / 25.0
        else:
            df["time_s"] = np.arange(len(df)) / 25.0
    # make sure expected columns numeric
    for c in ["x_m","y_m","speed_m_s","acc_m_s2","dir_deg","cx_px","cy_px"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def compute_track_features(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for tid, g in df.groupby("track_id"):
        g = g.sort_values("time_s").reset_index(drop=True)
        n = len(g)
        frames_seen = n

        speeds = g["speed_m_s"].dropna().astype(float).values if "speed_m_s" in g.columns else np.array([])
        if (speeds.size == 0 or np.isnan(speeds).all()) and ("x_m" in g.columns and "y_m" in g.columns):
            est = []
            times = g["time_s"].values
            for i in range(len(g)):
                if i == 0:
                    est.append(np.nan)
                else:
                    dt = safe_float(times[i] - times[i-1], 1.0/25.0)
                    dx = safe_float(g.loc[i,"x_m"] - g.loc[i-1,"x_m"], 0.0)
                    dy = safe_float(g.loc[i,"y_m"] - g.loc[i-1,"y_m"], 0.0)
                    est.append(math.hypot(dx, dy) / (dt if dt>0 else 1.0))
            speeds = np.array([v for v in est if not np.isnan(v)]) if len(est)>0 else np.array([])

        avg_speed = float(np.nanmean(speeds)) if speeds.size>0 else 0.0
        max_speed = float(np.nanmax(speeds)) if speeds.size>0 else 0.0
        var_speed = float(np.nanvar(speeds)) if speeds.size>0 else 0.0

        accs = g["acc_m_s2"].dropna().astype(float).values if "acc_m_s2" in g.columns else np.array([])
        if accs.size == 0:
            # estimate from speed deltas
            acc_est = []
            times = g["time_s"].values
            sp_all = np.concatenate([speeds, np.zeros(max(0, len(g)-len(speeds)))]) if len(speeds)>0 else np.zeros(len(g))
            for i in range(1, len(sp_all)):
                dt = safe_float(times[i] - times[i-1], 1.0/25.0)
                acc_est.append((sp_all[i] - sp_all[i-1]) / (dt if dt>0 else 1.0))
            accs = np.array(acc_est) if len(acc_est)>0 else np.array([])

        avg_abs_acc = float(np.nanmean(np.abs(accs))) if accs.size>0 else 0.0
        max_abs_acc = float(np.nanmax(np.abs(accs))) if accs.size>0 else 0.0
        var_acc = float(np.nanvar(accs)) if accs.size>0 else 0.0

        # jerk
        jerk = []
        if len(accs) >= 2:
            times = g["time_s"].values
            for i in range(1, len(accs)):
                dt = safe_float(times[i] - times[i-1], 1.0/25.0)
                jerk.append((accs[i] - accs[i-1]) / (dt if dt>0 else 1.0))
        avg_abs_jerk = float(np.nanmean(np.abs(jerk))) if len(jerk)>0 else 0.0

        # yawrate
        yawrate = []
        if "dir_deg" in g.columns:
            dirs = g["dir_deg"].values
            times = g["time_s"].values
            for i in range(1, len(dirs)):
                try:
                    d = float(dirs[i]) - float(dirs[i-1])
                    if d > 180: d -= 360
                    if d < -180: d += 360
                    dt = safe_float(times[i] - times[i-1], 1.0/25.0)
                    yawrate.append(abs(d) / (dt if dt>0 else 1.0))
                except:
                    pass
        avg_yawrate = float(np.nanmean(yawrate)) if len(yawrate)>0 else 0.0

        # distance
        if "x_m" in g.columns and "y_m" in g.columns and g["x_m"].notna().any():
            dist = 0.0
            for i in range(1, len(g)):
                dx = safe_float(g.loc[i,"x_m"] - g.loc[i-1,"x_m"], 0.0)
                dy = safe_float(g.loc[i,"y_m"] - g.loc[i-1,"y_m"], 0.0)
                dist += math.hypot(dx, dy)
        else:
            duration = safe_float(g["time_s"].iloc[-1] - g["time_s"].iloc[0], (len(g)-1)/25.0) if len(g)>=2 else 0.0
            dist = avg_speed * duration

        rows = {
            "track_id": int(tid),
            "frames_seen": n,
            "avg_speed_m_s": avg_speed,
            "max_speed_m_s": max_speed,
            "var_speed": var_speed,
            "avg_abs_acc_m_s2": avg_abs_acc,
            "max_abs_acc_m_s2": max_abs_acc,
            "var_acc": var_acc,
            "avg_abs_jerk": avg_abs_jerk,
            "avg_yawrate_deg_s": avg_yawrate,
            "total_distance_m": dist
        }
        rows["prop_high_acc"] = float((np.abs(accs) > 1.2).sum() / (len(accs) if len(accs)>0 else 1))
        rows["prop_high_speed"] = float((speeds > 5.0).sum() / (len(speeds) if len(speeds)>0 else 1))
        rows["median_speed"] = float(np.nanmedian(speeds)) if speeds.size>0 else 0.0
        rows["last_speed"] = float(speeds[-1]) if speeds.size>0 else 0.0

        rows["raw_speed_count"] = len(speeds)
        rows["raw_acc_count"] = len(accs)

        rows_list = rows
        rows_list = rows
        rows_list = rows
        rows_list = rows
        rows_list = rows

        rows = rows_list
        rows_out = rows
        rows = rows_out

        rows = rows_out
        rows = rows_out

        rows = rows_out

        rows = rows_out
        rows = rows_out

        rows = rows_out

        rows = rows_out

        rows = rows_out

        yield rows

def aggression_score_from_features(feat_df: pd.DataFrame) -> np.ndarray:
    """
    Compute aggression score s in [0,1] per row using normalized max_speed and avg_abs_acc.
    s = normalized( w1*max_speed + w2*avg_abs_acc ), min-max clipped.
    """
    a = feat_df.copy()
    # choose weights
    w1, w2 = 1.0, 0.8
    x = []
    for _, r in a.iterrows():
        x.append(w1 * safe_float(r["max_speed_m_s"], 0.0) + w2 * safe_float(r["avg_abs_acc_m_s2"], 0.0))
    x = np.array(x, dtype=float)
    if x.size == 0:
        return np.array([])
    lo = np.nanpercentile(x, 5)
    hi = np.nanpercentile(x, 95)
    if hi - lo < 1e-6:
        s = np.clip((x - lo) / (abs(x).max() + 1e-6), 0.0, 1.0)
    else:
        s = np.clip((x - lo) / (hi - lo), 0.0, 1.0)
    return s

# ---------- Policy network ----------
class PolicyNet(nn.Module):
    def __init__(self, input_dim, hidden=HIDDEN, n_actions=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions)
        )
    def forward(self, x):
        logits = self.net(x)
        return logits

# ---------- training loop (REINFORCE) ----------
def train_policy(X: np.ndarray, s_array: np.ndarray, feature_names: List[str]):
    """
    X: N x D features
    s_array: N aggression scores in [0,1]
    """
    N, D = X.shape
    model = PolicyNet(D).to(DEVICE)
    opt = optim.Adam(model.parameters(), lr=LR)
    baseline = 0.0
    baseline_alpha = 0.01  # moving avg baseline

    # precompute rewards per action per sample
    # action idx: 0=Aggressive,1=Normal,2=Cautious
    rewards = np.zeros((N, 3), dtype=float)
    for i, s in enumerate(s_array):
        r_aggr = float(s)
        r_caut = float(1.0 - s)
        r_norm = float(max(0.0, 1.0 - 2.0 * abs(s - 0.5)))  # peaks at s=0.5
        rewards[i, 0] = np.clip(r_aggr, 0.0, 1.0)
        rewards[i, 1] = np.clip(r_norm, 0.0, 1.0)
        rewards[i, 2] = np.clip(r_caut, 0.0, 1.0)

    Xtorch = torch.tensor(X, dtype=torch.float32, device=DEVICE)

    for epoch in range(1, EPOCHS + 1):
        # sample minibatch indices (with replacement to stabilize)
        perm = np.random.choice(N, size=min(BATCH_SIZE, N), replace=False)
        xb = Xtorch[perm]
        logits = model(xb)
        # softmax probs
        probs = torch.softmax(logits, dim=-1)
        # sample actions (for on-policy) we can sample with probs; we can also use greedy for lower variance
        m = torch.distributions.Categorical(probs)
        actions = m.sample()  # tensor length batch
        logp = m.log_prob(actions)
        # gather rewards corresponding to chosen actions
        batch_rewards = torch.tensor(rewards[perm, :], dtype=torch.float32, device=DEVICE)
        chosen_rewards = batch_rewards.gather(1, actions.view(-1,1)).squeeze(1)

        # compute advantage = r - baseline
        avg_r = float(chosen_rewards.mean().item())
        advantage = chosen_rewards - baseline

        # REINFORCE loss = - E[ log pi(a|s) * advantage ]
        loss = -(logp * advantage.detach()).mean()

        opt.zero_grad()
        loss.backward()
        opt.step()

        # update baseline (moving average)
        baseline = baseline * (1 - baseline_alpha) + baseline_alpha * avg_r

        if epoch % 50 == 0 or epoch == 1:
            # compute mean expected reward on full dataset under current policy
            with torch.no_grad():
                logits_all = model(Xtorch)
                probs_all = torch.softmax(logits_all, dim=-1).cpu().numpy()
                expected_r = (probs_all * rewards).sum(axis=1).mean()
            print(f"Epoch {epoch:04d} loss={loss.item():.6f} baseline={baseline:.4f} mean_expected_reward={expected_r:.4f}")

    return model

# ---------- predict & save ----------
def predict_and_save(model: nn.Module, scaler: RobustScaler, feat_df: pd.DataFrame, feature_cols: List[str]):
    X = feat_df[feature_cols].fillna(0.0).values
    Xs = scaler.transform(X)
    Xt = torch.tensor(Xs, dtype=torch.float32, device=DEVICE)
    with torch.no_grad():
        logits = model(Xt)
        probs = torch.softmax(logits, dim=-1).cpu().numpy()
    action_idx = probs.argmax(axis=1)
    idx2label = {0: "Aggressive", 1: "Normal", 2: "Cautious"}
    pred_label = [idx2label[int(i)] for i in action_idx]
    pred_prob = probs.max(axis=1)
    out = pd.DataFrame({
        "track_id": feat_df["track_id"].values,
        "frames_seen": feat_df["frames_seen"].values,
        "avg_speed_m_s": feat_df["avg_speed_m_s"].values,
        "pred_label": pred_label,
        "pred_prob": pred_prob
    })
    os.makedirs(os.path.dirname(OUT_PRED), exist_ok=True)
    out.to_csv(OUT_PRED, index=False)
    print(f"Saved RL predictions: {OUT_PRED}")

# ---------- main ----------
def main():
    print("Loading intermediate CSV...")
    df = load_intermediate(INTERMEDIATE)
    print("Computing per-track features...")
    feat_rows = list(compute_track_features(df))
    feat_df = pd.DataFrame(feat_rows)
    if feat_df.empty:
        raise RuntimeError("No tracks found in intermediate.csv")
    # features to use
    feature_cols = [
        "avg_speed_m_s", "max_speed_m_s", "median_speed", "last_speed",
        "avg_abs_acc_m_s2", "max_abs_acc_m_s2", "avg_abs_jerk",
        "avg_yawrate_deg_s", "prop_high_acc", "prop_high_speed",
        "var_speed", "var_acc", "total_distance_m"
    ]
    # ensure all present
    for c in feature_cols:
        if c not in feat_df.columns:
            feat_df[c] = 0.0

    # drop extremely short tracks from training (but will be predicted later)
    train_mask = feat_df["frames_seen"] >= MIN_FRAMES
    if train_mask.sum() < 10:
        print("Warning: too few tracks for RL training (found {}). Training anyway on available tracks.".format(train_mask.sum()))
        train_mask = feat_df["frames_seen"] >= 1

    X_train_df = feat_df[train_mask].reset_index(drop=True)
    # compute aggression score
    s_all = aggression_score_from_features(X_train_df)

    # scaler
    scaler = RobustScaler().fit(X_train_df[feature_cols].values)
    X_train = scaler.transform(X_train_df[feature_cols].values)

    print(f"Training RL policy on {X_train.shape[0]} tracks, input dim={X_train.shape[1]}")
    model = train_policy(X_train, s_all, feature_cols)
    # save policy
    os.makedirs(os.path.dirname(OUT_POLICY), exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "features": feature_cols}, OUT_POLICY)
    print("Saved RL policy to", OUT_POLICY)

    # Predict on all tracks (use same scaler)
    predict_and_save(model, scaler, feat_df, feature_cols)

if __name__ == "__main__":
    main()
