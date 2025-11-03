# src/train_behavior_classifier.py
"""
Train a behavior classifier on ../output/vehicle_embeddings.csv
Outputs model: ../output/behavior_model.pkl
Outputs predictions: ../output/behavior_predictions.csv
"""
import os
import joblib
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score
from sklearn.preprocessing import StandardScaler

EMB_IN = "../output/vehicle_embeddings.csv"
OUT_MODEL = "../output/behavior_model.pkl"
OUT_PRED = "../output/behavior_predictions.csv"
RANDOM_STATE = 42

def heuristic_labels(df):
    for c in ["avg_speed_m_s","max_speed_m_s","avg_acc_m_s2","total_distance_m"]:
        if c not in df.columns:
            df[c] = 0.0
    p75_max = np.percentile(df["avg_speed_m_s"].dropna(), 75) if df["avg_speed_m_s"].dropna().size>0 else 0.5
    p75_acc = np.percentile(df["avg_acc_m_s2"].dropna(), 75) if df["avg_acc_m_s2"].dropna().size>0 else 0.5
    p25_speed = np.percentile(df["avg_speed_m_s"].dropna(), 25) if df["avg_speed_m_s"].dropna().size>0 else 0.25
    def label_row(r):
        if (r["avg_speed_m_s"] >= p75_max) or (r["avg_acc_m_s2"] >= p75_acc):
            return "Aggressive"
        if (r["avg_speed_m_s"] <= p25_speed):
            return "Cautious"
        return "Normal"
    df["label"] = df.apply(label_row, axis=1)
    return df

def main():
    if not os.path.exists(EMB_IN):
        raise FileNotFoundError(EMB_IN + " not found. Run extract_embeddings_from_conv3d.py first.")
    df = pd.read_csv(EMB_IN)
    if "label" not in df.columns and "behavior_label" not in df.columns:
        df = heuristic_labels(df)
    if "behavior_label" in df.columns:
        df["label"] = df["behavior_label"]
    feat_cols = [c for c in df.columns if c.startswith("emb_")]
    if len(feat_cols) == 0:
        raise RuntimeError("No embedding columns (emb_*) found in vehicle_embeddings.csv")
    X = df[feat_cols].fillna(0.0).values
    y = df["label"].values
    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)
    X_train, X_val, y_train, y_val = train_test_split(Xs, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y)
    clf = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)
    clf.fit(X_train, y_train)
    ypred = clf.predict(X_val)
    print("Validation acc:", accuracy_score(y_val, ypred))
    print(classification_report(y_val, ypred, zero_division=0))
    joblib.dump({"model": clf, "scaler": scaler, "feat_cols": feat_cols}, OUT_MODEL)
    print("Saved model to", OUT_MODEL)
    # predict all
    probs = clf.predict_proba(Xs)
    preds = clf.predict(Xs)
    out = df[["track_id","frames_seen","avg_speed_m_s"]].copy()
    out["pred_label"] = preds
    out["pred_prob"] = probs.max(axis=1)
    out.to_csv(OUT_PRED, index=False)
    print("Saved predictions to", OUT_PRED)

if __name__ == "__main__":
    main()
