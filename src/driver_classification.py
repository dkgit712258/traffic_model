# src/driver_classification.py
"""
Robust driver-type classifier:

- Reads ../output/driver_behavior.csv (created by aggregate_features.py)
- Optionally reads ../output/driver_labels_gt.csv for ground-truth labels (columns: track_id,label)
- If no GT provided, creates heuristic labels (configurable)
- Trains RandomForest with imputation, scaling inside a Pipeline
- Uses StratifiedKFold CV and GridSearch for a small hyperparam search
- Writes predictions, model, and confusion matrix to ../output/
"""

import os
import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# ---------------- Paths ---------------- #
INPUT_FILE = Path("../output/driver_behavior.csv")
GT_LABELS_FILE = Path("../output/driver_labels_gt.csv")  # optional ground truth
OUTPUT_PRED_CSV = Path("../output/driver_labels_predicted.csv")
OUTPUT_MODEL_FILE = Path("../output/driver_model.joblib")
OUTPUT_CONF_MATRIX = Path("../output/driver_confusion_matrix.png")

RANDOM_STATE = 42

# ---------------- Heuristic label function ---------------- #
def heuristic_labels(df,
                     speed_thresh_high=None,
                     jerk_thresh=None,
                     lane_change_thresh=1):
    """
    Create heuristic labels if no ground truth exists.
    Logic (tunable):
      - Aggressive: max_speed high OR high avg_jerk OR many lane changes
      - Cautious: low avg_speed and high frames_seen (long slow trips)
      - Normal: otherwise
    Thresholds can be provided or computed from percentiles.
    """
    d = df.copy()
    # ensure columns present
    for c in ["avg_speed_m_s", "max_speed_m_s", "avg_jerk", "lane_changes", "frames_seen"]:
        if c not in d.columns:
            d[c] = 0.0

    # compute defaults from percentiles if not provided
    if speed_thresh_high is None:
        speed_thresh_high = np.percentile(d["max_speed_m_s"].dropna(), 85)  # aggressive if in top 15%
    if jerk_thresh is None:
        jerk_thresh = np.percentile(d["avg_jerk"].dropna().fillna(0), 80)

    labels = []
    for _, row in d.iterrows():
        if (row["max_speed_m_s"] >= speed_thresh_high) or (row["avg_jerk"] >= jerk_thresh) or (row["lane_changes"] >= lane_change_thresh + 0):
            labels.append("Aggressive")
        elif (row["avg_speed_m_s"] < 0.5) and (row["frames_seen"] > 100):
            labels.append("Cautious")
        else:
            labels.append("Normal")
    return np.array(labels), {"speed_thresh_high": float(speed_thresh_high), "jerk_thresh": float(jerk_thresh)}

# ---------------- Main pipeline ---------------- #
def load_and_prepare():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"{INPUT_FILE} not found. Run aggregate_features.py first.")

    df = pd.read_csv(INPUT_FILE)
    # Expected feature columns from aggregate step:
    expected = ["track_id", "lane_changes", "straightness", "stop_ratio",
                "avg_speed_m_s", "max_speed_m_s", "avg_jerk", "max_jerk", "frames_seen"]
    # Take intersection to be robust
    features = [c for c in expected if c in df.columns]
    if "track_id" not in df.columns:
        df = df.reset_index().rename(columns={"index": "track_id"})
    X = df[features].copy()
    return df, X, features

def get_labels(df):
    # If GT available, use it
    if GT_LABELS_FILE.exists():
        gt = pd.read_csv(GT_LABELS_FILE)
        if "track_id" not in gt.columns or "label" not in gt.columns:
            raise ValueError("GT labels file must contain 'track_id' and 'label' columns.")
        merged = df.merge(gt[["track_id", "label"]], on="track_id", how="left")
        if merged["label"].isna().all():
            raise ValueError("GT labels file found but no labels matched. Check track_id values.")
        labels = merged["label"].fillna("Unknown")
        print("Using provided ground-truth labels. Unknown labels will be dropped from training.")
        return labels.values, True
    # else create heuristic labels
    labels, meta = heuristic_labels(df)
    print(f"Created heuristic labels with params: {meta}")
    return labels, False

def train_and_evaluate(X, y):
    # drop samples with unknown labels if GT provided
    mask = (y != "Unknown")
    X = X[mask]
    y = np.array(y)[mask]

    # encode labels
    le = LabelEncoder()
    y_enc = le.fit_transform(y)
    classes = le.classes_
    print("Classes:", classes)

    # pipeline
    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced"))
    ])

    # small grid for speed
    param_grid = {
        "clf__n_estimators": [100, 250],
        "clf__max_depth": [6, 12, None],
        "clf__min_samples_leaf": [1, 3]
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    gs = GridSearchCV(pipe, param_grid, cv=cv, scoring="f1_macro", n_jobs=-1, verbose=1)
    gs.fit(X, y_enc)

    print(f"Best params: {gs.best_params_}")
    best_model = gs.best_estimator_

    # OOF predictions for robust estimate
    oof_pred = cross_val_predict(best_model, X, y_enc, cv=cv, method="predict", n_jobs=-1)
    print("\n--- OOF Classification Report ---")
    print(classification_report(y_enc, oof_pred, target_names=le.classes_))

    # Confusion matrix
    cm = confusion_matrix(y_enc, oof_pred, labels=np.arange(len(le.classes_)))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
    fig, ax = plt.subplots(figsize=(6, 6))
    disp.plot(ax=ax, cmap="Blues", values_format="d")
    plt.title("OOF Confusion Matrix")
    plt.savefig(OUTPUT_CONF_MATRIX, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Saved confusion matrix to {OUTPUT_CONF_MATRIX}")

    # final fit on all data for deployment
    best_model.fit(X, y_enc)
    joblib.dump({"model": best_model, "label_encoder": le, "feature_columns": list(X.columns)}, OUTPUT_MODEL_FILE)
    print(f"Saved model to {OUTPUT_MODEL_FILE}")

    # return fitted model and label encoder
    return best_model, le

def predict_and_save(df, X, model, le):
    # Predict for all rows (including those flagged Unknown earlier)
    # first ensure columns align
    features = model.named_steps.get("clf") and X.columns
    preds_enc = model.predict(X)
    preds = le.inverse_transform(preds_enc)
    out = df[["track_id"]].copy()
    out["predicted_driver_type"] = preds
    out.to_csv(OUTPUT_PRED_CSV, index=False)
    print(f"Saved predictions to {OUTPUT_PRED_CSV}")

def run():
    df, X, feature_cols = load_and_prepare()
    y, used_gt = get_labels(df)

    # If GT exists and has many classes we still do same workflow
    # If dataset very small, use a simple train/test split instead of GridSearch to avoid CV issues
    if len(df) < 30:
        print("Small dataset detected (<30 samples). Using train/test split and a single RandomForest (no GridSearch).")
        # simple fallback
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)
        le = LabelEncoder(); y_train_enc = le.fit_transform(y_train); y_test_enc = le.transform(y_test)
        pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE, class_weight="balanced"))
        ])
        pipe.fit(X_train, y_train_enc)
        preds = pipe.predict(X_test)
        print(classification_report(y_test_enc, preds, target_names=le.classes_))
        joblib.dump({"model": pipe, "label_encoder": le, "feature_columns": list(X.columns)}, OUTPUT_MODEL_FILE)
        print(f"Saved model to {OUTPUT_MODEL_FILE}")
        # Predict all
        preds_all = pipe.predict(X)
        preds_all_labels = le.inverse_transform(preds_all)
        df_out = df[["track_id"]].copy(); df_out["predicted_driver_type"] = preds_all_labels
        df_out.to_csv(OUTPUT_PRED_CSV, index=False)
        print(f"Saved predictions to {OUTPUT_PRED_CSV}")
        return

    # Normal CV + GridSearch path
    model, le = train_and_evaluate(X, y)
    # load the saved model artifact
    artifact = joblib.load(OUTPUT_MODEL_FILE)
    best_model = artifact["model"]
    label_encoder = artifact["label_encoder"]
    predict_and_save(df, X, best_model, label_encoder)

if __name__ == "__main__":
    run()
