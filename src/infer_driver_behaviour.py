# src/infer_driver_behavior.py
import os, numpy as np, pandas as pd, torch
from sklearn.preprocessing import RobustScaler
from sklearn.cluster import KMeans
from driver_behavior_dataset import build_sequences, aggregate_track_events
from driver_behavior_model import load_model, BehaviorLSTM

INTERMEDIATE = "../output/intermediate.csv"
MODEL_PT = "../output/behavior_lstm.pt"
OUT_WINDOW_PRED = "../output/driver_window_predictions.csv"
OUT_TRACK_AGG = "../output/driver_track_aggregates.csv"
OUT_HABIT = "../output/driver_habits.csv"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WINDOW = 32
STRIDE = 8

def main():
    # build sequences same as training
    X_list, y_list, track_ids, frame_idxs = build_sequences(INTERMEDIATE, window=WINDOW, stride=STRIDE, label_mode="heuristic")
    if len(X_list) == 0:
        raise RuntimeError("No sequences to infer.")
    # load model & scaler
    # model saved without explicit feat_cols; we must rebuild the scaler shape
    # load saved scaler if exists
    scaler_path = MODEL_PT.replace(".pt", "_scaler.pkl")
    scaler = None
    if os.path.exists(scaler_path):
        import joblib
        scaler = joblib.load(scaler_path)

    # build numpy arrays
    X = np.stack(X_list).astype(np.float32)
    N, T, F = X.shape
    if scaler is not None:
        flat = X.reshape(-1, F)
        flat = scaler.transform(flat)
        X = flat.reshape(N, T, F)

    model = BehaviorLSTM(F, hidden=128, n_layers=2, num_classes=2)
    state = torch.load(MODEL_PT, map_location=DEVICE)
    model.load_state_dict(state["state_dict"] if "state_dict" in state else state)
    model.to(DEVICE).eval()

    preds = []
    probs = []
    batch = 64
    import torch as th
    for i in range(0, N, batch):
        xb = th.tensor(X[i:i+batch], dtype=th.float32, device=DEVICE)
        with th.no_grad():
            logits = model(xb)
            p = torch.softmax(logits, dim=1).cpu().numpy()
            pred = p.argmax(axis=1)
            preds.extend(pred.tolist())
            probs.extend(p.max(axis=1).tolist())

    # save per-window predictions
    rows = []
    for i in range(N):
        rows.append({
            "track_id": int(track_ids[i]),
            "frame": int(frame_idxs[i]),
            "pred_hostile": int(preds[i]),
            "pred_prob": float(probs[i])
        })
    pd.DataFrame(rows).to_csv(OUT_WINDOW_PRED, index=False)
    print("Saved window predictions:", OUT_WINDOW_PRED)

    # aggregate per-track
    track_agg = aggregate_track_events(pd.DataFrame(rows))
    track_agg.to_csv(OUT_TRACK_AGG, index=False)
    print("Saved track aggregates:", OUT_TRACK_AGG)

    # cluster into 3 habits (Calm / Rational / Aggressive) using hostile_fraction + avg_speed + avg_abs_jerk
    cluster_cols = ["hostile_fraction","avg_speed_m_s","avg_abs_jerk"]
    Xc = track_agg[cluster_cols].fillna(0.0).values
    if len(Xc) >= 3:
        kmeans = KMeans(n_clusters=3, random_state=0, n_init=20).fit(Xc)
        labels = kmeans.labels_
        # map cluster index -> habit by ordering cluster means (score = hostile_fraction + 0.5*avg_speed + 0.8*avg_abs_jerk)
        scores = []
        for c in range(3):
            idx = np.where(labels==c)[0]
            if len(idx)==0:
                scores.append((c, -1))
            else:
                s = track_agg.iloc[idx][cluster_cols].values.mean(axis=0)
                score_val = s[0] + 0.5*s[1] + 0.8*s[2]
                scores.append((c, score_val))
        scores_sorted = sorted(scores, key=lambda x: x[1])
        mapping = {}
        # lowest -> Calm, mid -> Rational, highest -> Aggressive
        mapping[scores_sorted[0][0]] = "Calm"
        mapping[scores_sorted[1][0]] = "Rational"
        mapping[scores_sorted[2][0]] = "Aggressive"
        habit_labels = [mapping[int(l)] for l in labels]
        track_agg["habit_label"] = habit_labels
    else:
        track_agg["habit_label"] = "Unknown"

    track_agg.to_csv(OUT_HABIT, index=False)
    print("Saved habits file:", OUT_HABIT)

if __name__ == "__main__":
    main()
