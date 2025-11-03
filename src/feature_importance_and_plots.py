# src/feature_importance_and_plots.py
"""
Load RF pipeline saved at ../output/driver_rf_model.pkl,
compute feature importances, save CSV and a bar-plot PNG.
Outputs:
 - ../output/feature_importances.csv
 - ../output/feature_importances.png
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

MODEL_PATH = "../output/driver_rf_model.pkl"
OUT_CSV = "../output/feature_importances.csv"
OUT_PNG = "../output/feature_importances.png"

def load_model(path):
    if not os.path.exists(path):
        raise FileNotFoundError(path + " not found. Run train_on_summaries.py first.")
    return joblib.load(path)

def main():
    pipe = load_model(MODEL_PATH)
    # Extract steps
    if not hasattr(pipe, "named_steps") or "rf" not in pipe.named_steps:
        raise RuntimeError("Expected pipeline with a RandomForest 'rf' step.")
    rf = pipe.named_steps["rf"]
    # Need feature names. If scaler or pipeline has no stored feature names we require the user to provide them.
    # Try to infer from pipeline attributes (sklearn pipelines rarely store feature names).
    # Fallback: prompt for features via environment or use standard candidate list used in training.
    # We'll try a few common feature names (same order as training script).
    candidate = ["frames_seen","avg_speed_m_s","max_speed_m_s","avg_acc_m_s2","total_distance_m"]
    # if pipeline was trained on a different set, user must edit candidate variable manually.
    import inspect
    try:
        n_feats = rf.n_features_in_
    except Exception:
        n_feats = len(candidate)
    feature_names = candidate[:n_feats]
    if len(feature_names) != n_feats:
        # extend with generic names
        feature_names = feature_names + [f"f{i}" for i in range(len(feature_names), n_feats)]

    importances = rf.feature_importances_
    df = pd.DataFrame({"feature": feature_names, "importance": importances})
    df = df.sort_values("importance", ascending=False).reset_index(drop=True)
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    df.to_csv(OUT_CSV, index=False)
    print("Saved feature importances to", OUT_CSV)
    print(df.head(10))

    # Plot (matplotlib)
    plt.figure(figsize=(8,5))
    plt.bar(df["feature"], df["importance"])
    plt.xticks(rotation=30, ha="right")
    plt.title("Feature importances (RandomForest)")
    plt.tight_layout()
    plt.savefig(OUT_PNG)
    print("Saved plot to", OUT_PNG)

if __name__ == "__main__":
    main()
