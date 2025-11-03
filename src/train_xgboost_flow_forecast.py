# src/train_xgboost_flow_forecast.py
"""
Train XGBoost to forecast the next-window vehicle_count using past N_HISTORY windows of features.
Reads: ../output/joined_flow_vehicle_windows.csv
Saves model: ../output/xgb_flow_model.json and predictions CSV ../output/xgb_flow_preds.csv
Evaluates MAE/RMSE/MAPE using a walk-forward (time) split.
"""

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error
import xgboost as xgb
import joblib

JOINED = "../output/joined_flow_vehicle_windows.csv"
OUT_MODEL = "../output/xgb_flow_model.json"
OUT_PREDS = "../output/xgb_flow_preds.csv"

# hyperparams
N_HISTORY = 4   # use last 4 windows as features
TARGET = "vehicle_count"
RANDOM_STATE = 42

def load_joined(path=JOINED):
    if not os.path.exists(path):
        raise FileNotFoundError("Joined file missing: " + path)
    df = pd.read_csv(path)
    return df

def build_window_features(df, n_hist=N_HISTORY, feature_cols=None):
    # ensure df is sorted by start_time_s
    if "start_time_s" in df.columns:
        df = df.sort_values("start_time_s").reset_index(drop=True)
    elif "start_frame" in df.columns:
        df = df.sort_values("start_frame").reset_index(drop=True)
    else:
        df = df.reset_index(drop=True)

    # choose default features if none provided: all columns except start/end and target
    exclude = {"start_time_s","end_time_s","start_frame","end_frame","time_s","frame","time"}
    if feature_cols is None:
        feature_cols = [c for c in df.columns if c not in exclude and c != TARGET]
    # build sequences: for each index i >= n_hist, create flat vector of hist features for windows [i-n_hist,...,i-1], target is TARGET at i
    rows = []
    for i in range(n_hist, len(df)):
        hist = df.iloc[i-n_hist:i]
        target_val = df.iloc[i][TARGET] if TARGET in df.columns else None
        if target_val is None:
            continue
        feat = {}
        for h_idx in range(n_hist):
            offset = n_hist - h_idx
            row = hist.iloc[h_idx]
            for c in feature_cols:
                feat[f"{c}_t-{n_hist-h_idx}"] = row.get(c, 0.0)
        feat["target"] = target_val
        feat["idx"] = i
        rows.append(feat)
    feat_df = pd.DataFrame(rows)
    # drop rows with NaN target
    feat_df = feat_df.dropna(subset=["target"]).reset_index(drop=True)
    return feat_df, feature_cols

def train_and_evaluate(feat_df):
    # chronological train/val split: last 20% for validation
    n = len(feat_df)
    if n < 50:
        print("Warning: small dataset (n={}), proceed but results may be noisy".format(n))
    split_idx = int(n*0.8)
    train = feat_df.iloc[:split_idx]
    val = feat_df.iloc[split_idx:]
    X_train = train.drop(["target","idx"], axis=1)
    y_train = train["target"]
    X_val = val.drop(["target","idx"], axis=1)
    y_val = val["target"]

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)

    params = {
        "objective": "reg:squarederror",
        "eta": 0.05,
        "max_depth": 6,
        "subsample": 0.8,
        "colsample_bynode": 0.8,
        "seed": RANDOM_STATE,
        "verbosity": 1
    }
    evallist = [(dtrain, "train"), (dval, "eval")]
    num_round = 500
    bst = xgb.train(params, dtrain, num_round, evallist, early_stopping_rounds=30, verbose_eval=50)
    # preds
    y_pred = bst.predict(dval)
    mae = mean_absolute_error(y_val, y_pred)
    rmse = mean_squared_error(y_val, y_pred, squared=False)
    mape = np.mean(np.abs((y_val - y_pred) / (y_val + 1e-9))) * 100.0
    print("VAL metrics: MAE={:.4f}, RMSE={:.4f}, MAPE={:.2f}%".format(mae, rmse, mape))

    # save model
    os.makedirs(os.path.dirname(OUT_MODEL), exist_ok=True)
    bst.save_model(OUT_MODEL)
    print("Saved XGBoost model to", OUT_MODEL)

    # write predictions for validation window indices
    preds_df = val[["idx"]].copy().reset_index(drop=True)
    preds_df["y_true"] = y_val.values
    preds_df["y_pred"] = y_pred
    preds_df.to_csv(OUT_PREDS, index=False)
    print("Saved predictions to", OUT_PREDS)

    return bst, mae, rmse, mape

def main():
    df = load_joined(JOINED)
    print("Loaded joined windows:", len(df))
    feat_df, feat_cols = build_window_features(df, n_hist=N_HISTORY)
    print("Built feature matrix:", feat_df.shape, "using per-window features:", feat_cols)
    model, mae, rmse, mape = train_and_evaluate(feat_df)

if __name__ == "__main__":
    main()
