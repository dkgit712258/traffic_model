# src/predict_behavior_from_intermediate.py
"""
Robust behavior prediction from ../output/intermediate.csv

Behavior prediction logic:
 - If trained model ../output/behavior_model.pkl exists: use it (preferred).
 - Else: compute per-track features, run KMeans(k=3) on normalized features and map
         clusters to labels {Aggressive, Normal, Cautious} by cluster stats.
 - Tracks with very few frames (frames_seen < MIN_FRAMES) are labeled 'Insufficient'.
Outputs:
 - ../output/behavior_predictions_on_intermediate.csv
 - prints cluster summary to help you inspect results
"""
import os, math, numpy as np, pandas as pd
import joblib
from sklearn.cluster import KMeans
from sklearn.preprocessing import RobustScaler
from sklearn.metrics import pairwise_distances
import warnings
warnings.filterwarnings("ignore")

INTERMEDIATE = "../output/intermediate.csv"
BEHAV_MODEL = "../output/behavior_model.pkl"   # optional
OUT_PRED = "../output/behavior_predictions_on_intermediate.csv"
FPS_DEFAULT = 25.0
MIN_FRAMES = 8      # tracks with fewer frames -> Insufficient label
K = 3               # cluster count: Aggressive / Normal / Cautious

def safe_float(x, default=0.0):
    try:
        return float(x)
    except:
        return default

def load_intermediate(path=INTERMEDIATE):
    if not os.path.exists(path):
        raise FileNotFoundError(path + " not found")
    df = pd.read_csv(path)
    # ensure time available
    if "time_s" not in df.columns:
        if "frame" in df.columns:
            df["time_s"] = df["frame"] / FPS_DEFAULT
        elif "frame_id" in df.columns:
            df["time_s"] = df["frame_id"] / FPS_DEFAULT
        else:
            # if no time info assume equal spaced
            df["time_s"] = np.arange(len(df)) / FPS_DEFAULT
    # numeric conversion for important cols
    for c in ["x_m","y_m","speed_m_s","acc_m_s2","dir_deg","cx_px","cy_px"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df

def compute_per_track_features(df):
    rows = []
    for tid, g in df.groupby("track_id"):
        g = g.sort_values("time_s").reset_index(drop=True)
        n = len(g)
        frames_seen = n
        # speeds
        speeds = g["speed_m_s"].dropna().astype(float).values if "speed_m_s" in g.columns else np.array([])
        # if speeds missing, try compute from x_m/y_m
        if (speeds.size == 0 or np.isnan(speeds).all()) and ("x_m" in g.columns and "y_m" in g.columns):
            est = []
            for i in range(len(g)):
                if i == 0:
                    est.append(np.nan)
                else:
                    dt = safe_float(g.loc[i,"time_s"] - g.loc[i-1,"time_s"], 1.0/FPS_DEFAULT)
                    dx = safe_float(g.loc[i,"x_m"] - g.loc[i-1,"x_m"], 0.0)
                    dy = safe_float(g.loc[i,"y_m"] - g.loc[i-1,"y_m"], 0.0)
                    est.append(math.hypot(dx, dy) / (dt if dt>0 else 1.0))
            speeds = np.array([v for v in est if not np.isnan(v)]) if len(est)>0 else np.array([])

        avg_speed = float(np.nanmean(speeds)) if speeds.size>0 else 0.0
        max_speed = float(np.nanmax(speeds)) if speeds.size>0 else 0.0

        # acceleration
        accs = g["acc_m_s2"].dropna().astype(float).values if "acc_m_s2" in g.columns else np.array([])
        if accs.size == 0:
            # approximate acceleration from speed diffs
            acc_est = []
            times = g["time_s"].values
            sp_all = np.concatenate([speeds, np.zeros(max(0, len(g)-len(speeds)))]) if len(speeds)>0 else np.zeros(len(g))
            for i in range(1, len(sp_all)):
                dt = safe_float(times[i] - times[i-1], 1.0/FPS_DEFAULT)
                acc_est.append((sp_all[i] - sp_all[i-1]) / (dt if dt>0 else 1.0))
            accs = np.array(acc_est) if len(acc_est)>0 else np.array([])

        avg_abs_acc = float(np.nanmean(np.abs(accs))) if accs.size>0 else 0.0
        max_abs_acc = float(np.nanmax(np.abs(accs))) if accs.size>0 else 0.0

        # jerk (difference of acceleration)
        jerk = []
        if len(accs) >= 2:
            times = g["time_s"].values
            for i in range(1, len(accs)):
                dt = safe_float(times[i] - times[i-1], 1.0/FPS_DEFAULT)
                jerk.append((accs[i] - accs[i-1]) / (dt if dt>0 else 1.0))
        avg_abs_jerk = float(np.nanmean(np.abs(jerk))) if len(jerk)>0 else 0.0

        # direction change (yaw rate) — if dir_deg present
        yawrate = []
        if "dir_deg" in g.columns:
            dirs = g["dir_deg"].values
            for i in range(1, len(dirs)):
                try:
                    d = float(dirs[i]) - float(dirs[i-1])
                    # wrap to -180..180
                    if d > 180: d -= 360
                    if d < -180: d += 360
                    dt = safe_float(g.loc[i, "time_s"] - g.loc[i-1, "time_s"], 1.0/FPS_DEFAULT)
                    yawrate.append(abs(d) / (dt if dt>0 else 1.0))
                except:
                    pass
        avg_yawrate = float(np.nanmean(yawrate)) if len(yawrate)>0 else 0.0

        # distance travelled (prefer x_m/y_m if present)
        if "x_m" in g.columns and "y_m" in g.columns and g["x_m"].notna().any():
            dist = 0.0
            for i in range(1, len(g)):
                dx = safe_float(g.loc[i,"x_m"] - g.loc[i-1,"x_m"], 0.0)
                dy = safe_float(g.loc[i,"y_m"] - g.loc[i-1,"y_m"], 0.0)
                dist += math.hypot(dx, dy)
        else:
            # approximate as avg_speed * duration
            if len(g) >= 2:
                duration = safe_float(g["time_s"].iloc[-1] - g["time_s"].iloc[0], (len(g)-1)/FPS_DEFAULT)
            else:
                duration = 0.0
            dist = avg_speed * duration

        rows = {
            "track_id": int(tid),
            "frames_seen": int(frames_seen),
            "avg_speed_m_s": avg_speed,
            "max_speed_m_s": max_speed,
            "avg_abs_acc_m_s2": avg_abs_acc,
            "max_abs_acc_m_s2": max_abs_acc,
            "avg_abs_jerk": avg_abs_jerk,
            "avg_yawrate_deg_s": avg_yawrate,
            "total_distance_m": dist
        }
        rows["speed_var"] = float(np.nanvar(speeds)) if speeds.size>0 else 0.0
        rows["acc_var"] = float(np.nanvar(accs)) if accs.size>0 else 0.0
        rows["prop_high_acc"] = float((np.abs(accs) > 1.5).sum() / (len(accs) if len(accs)>0 else 1))
        rows["prop_high_speed"] = float((speeds > 5.0).sum() / (len(speeds) if len(speeds)>0 else 1))  # threshold 5 m/s ~ 18 km/h
        rows["mean_speed_last3"] = float(np.mean(speeds[-3:])) if speeds.size>0 else 0.0
        rows["median_speed"] = float(np.nanmedian(speeds)) if speeds.size>0 else 0.0

        yield rows

def cluster_and_label(feat_df, k=K):
    # drop insufficient tracks but keep record
    sufficient_mask = feat_df["frames_seen"] >= MIN_FRAMES
    sufficient = feat_df[sufficient_mask].reset_index(drop=True)
    insufficient = feat_df[~sufficient_mask].copy()

    if sufficient.shape[0] == 0:
        # fallback: label all as Insufficient
        out = insufficient.copy()
        out["pred_label"] = "Insufficient"
        out["pred_prob"] = 1.0
        return out

    # features to use for clustering
    use_cols = ["avg_speed_m_s","max_speed_m_s","avg_abs_acc_m_s2","avg_abs_jerk","total_distance_m","speed_var","prop_high_acc","median_speed"]
    X = sufficient[use_cols].fillna(0.0).values
    scaler = RobustScaler().fit(X)
    Xs = scaler.transform(X)

    # KMeans with multiple inits for stability
    km = KMeans(n_clusters=k, n_init=20, random_state=0)
    labels = km.fit_predict(Xs)
    centers = km.cluster_centers_

    # compute cluster stats to map cluster -> label
    label_stats = []
    for c in range(k):
        ids = np.where(labels==c)[0]
        if len(ids)==0:
            stats = {"cluster":c, "mean_speed":0.0, "mean_acc":0.0, "count":0}
        else:
            stats = {
                "cluster": c,
                "mean_speed": float(np.mean(X[ids, use_cols.index("avg_speed_m_s")])),
                "mean_acc": float(np.mean(X[ids, use_cols.index("avg_abs_acc_m_s2")])),
                "count": len(ids)
            }
        label_stats.append(stats)
    # map clusters: define score = mean_speed + 0.8*mean_acc ; higher score -> Aggressive
    for s in label_stats:
        s["score"] = s["mean_speed"] + 0.8 * s["mean_acc"]
    # sort clusters by score
    sorted_clusters = sorted(label_stats, key=lambda x: x["score"])
    # lowest -> Cautious, middle -> Normal, highest -> Aggressive
    cluster_to_label = {}
    if len(sorted_clusters) >= 3:
        cluster_to_label[sorted_clusters[0]["cluster"]] = "Cautious"
        cluster_to_label[sorted_clusters[1]["cluster"]] = "Normal"
        cluster_to_label[sorted_clusters[2]["cluster"]] = "Aggressive"
    else:
        # fallback mapping if k<3
        for i, s in enumerate(sorted_clusters):
            cluster_to_label[s["cluster"]] = ["Cautious","Aggressive"][i] if len(sorted_clusters)==2 else "Normal"

    # compute soft confidence: use negative distance to assigned centroid, softmax over clusters
    dists = pairwise_distances(Xs, centers, metric="euclidean")  # n x k
    # for each sample, convert distances to probabilities (closer -> higher prob)
    neg = -dists
    # numeric stable softmax
    ex = np.exp(neg - neg.max(axis=1, keepdims=True))
    probs = ex / (ex.sum(axis=1, keepdims=True) + 1e-9)
    assigned_prob = np.max(probs, axis=1)
    assigned_cluster = labels
    rows = []
    for i, ridx in enumerate(sufficient.index):
        cluster = int(assigned_cluster[i])
        lab = cluster_to_label.get(cluster, "Normal")
        prob = float(assigned_prob[i])
        r = sufficient.loc[ridx].to_dict()
        r.update({"pred_label": lab, "pred_prob": prob})
        rows.append(r)
    out_df = pd.DataFrame(rows)

    # add back insufficient with label Insufficient and prob 0.0
    if not insufficient.empty:
        insufficient = insufficient.copy()
        insufficient["pred_label"] = "Insufficient"
        insufficient["pred_prob"] = 0.0
        out_df = pd.concat([out_df, insufficient], ignore_index=True, sort=False)

    # ensure ordering by track_id
    out_df = out_df.sort_values("track_id").reset_index(drop=True)
    return out_df

def main():
    df = load_intermediate(INTERMEDIATE)
    feat_rows = list(compute_per_track_features(df))
    feat_df = pd.DataFrame(feat_rows)
    if feat_df.empty:
        raise RuntimeError("No tracks found in intermediate.csv")

    # If trained classifier exists, use it (prefer this for best results)
    if os.path.exists(BEHAV_MODEL):
        try:
            pack = joblib.load(BEHAV_MODEL)
            clf = pack["model"]
            scaler = pack.get("scaler", None)
            feat_cols = pack.get("feat_cols", None)
            # If classifier expects embeddings only use them; otherwise combine features
            if feat_cols is not None and all(c.startswith("emb_") for c in feat_cols):
                # need embeddings: try to extract (fallback to cluster approach if embeddings missing)
                print("Trained behavior model expects embeddings. Falling back to clustering if embeddings not available.")
                use_model = False
            else:
                # use model on our computed features if applicable
                use_model = True
            if use_model:
                # align features: pick numeric columns present in both
                Xcols = [c for c in feat_df.columns if c not in ("track_id",)]
                X = feat_df[Xcols].fillna(0.0).values
                if scaler is not None:
                    try:
                        Xs = scaler.transform(X)
                    except Exception:
                        Xs = X
                else:
                    Xs = X
                preds = clf.predict(Xs)
                probs = clf.predict_proba(Xs).max(axis=1) if hasattr(clf, "predict_proba") else np.ones(len(preds)) * 0.7
                out = feat_df[["track_id","frames_seen","avg_speed_m_s"]].copy()
                out["pred_label"] = preds
                out["pred_prob"] = probs
                out.to_csv(OUT_PRED, index=False)
                print("Used trained classifier:", BEHAV_MODEL)
                print(out["pred_label"].value_counts())
                return
        except Exception as e:
            print("Failed to use trained model, falling back to clustering. Error:", e)

    # Otherwise cluster and label
    labeled = cluster_and_label(feat_df, k=K)
    # save selected columns
    out_cols = ["track_id","frames_seen","avg_speed_m_s","pred_label","pred_prob"]
    for c in out_cols:
        if c not in labeled.columns:
            labeled[c] = 0.0 if c=="pred_prob" else ""
    labeled[out_cols].to_csv(OUT_PRED, index=False)
    print("Saved predictions (clustering fallback):", OUT_PRED)
    print(labeled["pred_label"].value_counts())
    # Print cluster detail for debugging
    try:
        print("\nSample of features and assigned labels (first 10):")
        print(labeled.sort_values("track_id").head(10).to_string(index=False))
    except:
        pass

if __name__ == "__main__":
    main()
