# src/detect_track_realtime_with_rl.py
"""
Real-time detection + tracking + RL policy inference.

Outputs:
 - ../output/annotated_realtime_rl.mp4  (annotated video)
 - ../output/behavior_predictions_live.csv  (latest label/prob per track)
Notes:
 - Expects rl policy at ../output/rl_driver_policy.pt (saved dict with "state_dict" and "features")
 - Optional scaler at ../output/rl_scaler.pkl (joblib dump of sklearn RobustScaler)
"""

import os, time, math, collections, joblib
from collections import deque, defaultdict
import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from sklearn.preprocessing import RobustScaler

# ---------- CONFIG ----------
VIDEO_PATH = "../input/vehicles.mp4"    # change to your path (or ../input/vehicles.mp4)
OUT_VIDEO = "../output/annotated_realtime_rl.mp4"
PRED_CSV = "../output/behavior_predictions_live.csv"
POLICY_PATH = "../output/rl_driver_policy.pt"
SCALER_PATH = "../output/rl_scaler.pkl"   # optional
FPS_FALLBACK = 25.0
N_HISTORY = 8      # how many recent frames to keep per track for feature calc
MIN_FRAMES_PRED = 4   # minimum frames per track to attempt reliable prediction
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Drawing colors
COLORS = {"Aggressive": (0,0,255), "Normal": (0,255,255), "Cautious": (0,255,0), "Insufficient": (200,200,200)}

# ---------- Policy network must match saved network shape ----------
class PolicyNet(nn.Module):
    def __init__(self, input_dim, hidden=64, n_actions=3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions)
        )
    def forward(self, x):
        return self.net(x)

# ---------- Utilities ----------
def safe_float(x, default=0.0):
    try:
        return float(x)
    except:
        return default

def load_policy(path=POLICY_PATH, device=DEVICE):
    if not os.path.exists(path):
        return None
    data = torch.load(path, map_location=device)
    state = data.get("state_dict", data)
    feat_cols = data.get("features", None)
    # infer input dim from length of feat_cols
    input_dim = len(feat_cols) if feat_cols is not None else None
    return {"state_dict": state, "features": feat_cols, "input_dim": input_dim}

def build_feature_from_buffer(buf: deque):
    """
    buf: deque of dicts with keys: time_s, x_m, y_m, speed_m_s, acc_m_s2, dir_deg
    Returns dictionary of features used by RL model.
    """
    rows = list(buf)
    n = len(rows)
    out = {"frames_seen": n}
    if n == 0:
        # zero features
        keys = ["avg_speed_m_s","max_speed_m_s","median_speed","last_speed",
                "avg_abs_acc_m_s2","max_abs_acc_m_s2","avg_abs_jerk",
                "avg_yawrate_deg_s","prop_high_acc","prop_high_speed",
                "var_speed","var_acc","total_distance_m"]
        for k in keys:
            out[k] = 0.0
        return out

    # speeds
    speeds = np.array([safe_float(r.get("speed_m_s", np.nan)) for r in rows], dtype=float)
    speeds = speeds[~np.isnan(speeds)] if speeds.size > 0 else np.array([])
    avg_speed = float(np.nanmean(speeds)) if speeds.size>0 else 0.0
    max_speed = float(np.nanmax(speeds)) if speeds.size>0 else 0.0
    median_speed = float(np.nanmedian(speeds)) if speeds.size>0 else 0.0
    last_speed = float(speeds[-1]) if speeds.size>0 else 0.0
    var_speed = float(np.nanvar(speeds)) if speeds.size>0 else 0.0

    # accs
    accs = np.array([safe_float(r.get("acc_m_s2", np.nan)) for r in rows], dtype=float)
    accs = accs[~np.isnan(accs)] if accs.size > 0 else np.array([])
    avg_abs_acc = float(np.nanmean(np.abs(accs))) if accs.size>0 else 0.0
    max_abs_acc = float(np.nanmax(np.abs(accs))) if accs.size>0 else 0.0
    var_acc = float(np.nanvar(accs)) if accs.size>0 else 0.0

    # jerk (delta acc)
    jerk = []
    if accs.size >= 2:
        for i in range(1, len(accs)):
            jerk.append((accs[i] - accs[i-1]))
    avg_abs_jerk = float(np.nanmean(np.abs(jerk))) if len(jerk)>0 else 0.0

    # yawrate
    yawrate = []
    dirs = [r.get("dir_deg", None) for r in rows]
    times = [r.get("time_s", None) for r in rows]
    for i in range(1, len(dirs)):
        if dirs[i] is None or dirs[i-1] is None or times[i] is None or times[i-1] is None:
            continue
        try:
            d = float(dirs[i]) - float(dirs[i-1])
            if d > 180: d -= 360
            if d < -180: d += 360
            dt = safe_float(times[i] - times[i-1], 1.0/FPS_FALLBACK)
            yawrate.append(abs(d) / (dt if dt>0 else 1.0))
        except:
            pass
    avg_yawrate = float(np.nanmean(yawrate)) if len(yawrate)>0 else 0.0

    # distance via x_m/y_m
    dist = 0.0
    pos = [(r.get("x_m", None), r.get("y_m", None)) for r in rows]
    for i in range(1, len(pos)):
        if pos[i][0] is None or pos[i-1][0] is None:
            continue
        dx = safe_float(pos[i][0] - pos[i-1][0], 0.0)
        dy = safe_float(pos[i][1] - pos[i-1][1], 0.0)
        dist += math.hypot(dx, dy)

    prop_high_acc = float((np.abs(accs) > 1.2).sum() / (len(accs) if len(accs)>0 else 1))
    prop_high_speed = float((speeds > 5.0).sum() / (len(speeds) if len(speeds)>0 else 1))

    out.update({
        "avg_speed_m_s": avg_speed,
        "max_speed_m_s": max_speed,
        "median_speed": median_speed,
        "last_speed": last_speed,
        "avg_abs_acc_m_s2": avg_abs_acc,
        "max_abs_acc_m_s2": max_abs_acc,
        "var_speed": var_speed,
        "var_acc": var_acc,
        "avg_abs_jerk": avg_abs_jerk,
        "avg_yawrate_deg_s": avg_yawrate,
        "prop_high_acc": prop_high_acc,
        "prop_high_speed": prop_high_speed,
        "total_distance_m": dist
    })
    return out

# ---------- Main ----------
def main():
    os.makedirs("../output", exist_ok=True)
    # Load policy (state and feature names)
    pol = load_policy(POLICY_PATH, device=DEVICE)
    use_policy = False
    model = None
    feat_cols = None
    if pol is not None:
        feat_cols = pol.get("features", None)
        if feat_cols is not None:
            input_dim = len(feat_cols)
            model = PolicyNet(input_dim).to(DEVICE)
            try:
                model.load_state_dict(pol["state_dict"])
                model.eval()
                use_policy = True
                print("Loaded RL policy:", POLICY_PATH)
            except Exception as e:
                print("Failed loading policy state_dict:", e)
                use_policy = False
        else:
            print("Policy file found but 'features' missing; will attempt clustering fallback.")
    else:
        print("No policy file found. Will run clustering/heuristic fallback.")

    # try load scaler if present
    scaler = None
    if os.path.exists(SCALER_PATH):
        try:
            scaler = joblib.load(SCALER_PATH)
            print("Loaded scaler:", SCALER_PATH)
        except Exception as e:
            print("Failed to load scaler:", e)
            scaler = None

    # YOLO + DeepSORT
    model_yolo = YOLO("yolov8n.pt")   # change if you want larger
    tracker = DeepSort(max_age=30)

    cap = cv2.VideoCapture(VIDEO_PATH)
    if not cap.isOpened():
        raise RuntimeError("Error opening video: " + VIDEO_PATH)
    fps = cap.get(cv2.CAP_PROP_FPS) or FPS_FALLBACK
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(OUT_VIDEO, fourcc, fps, (w, h))
    print(f"Processing {VIDEO_PATH} -> {OUT_VIDEO}, {w}x{h} @ {fps}fps")

    # per-track history buffers
    history = defaultdict(lambda: deque(maxlen=N_HISTORY))  # track_id -> deque of per-frame dicts
    last_pred = {}   # track_id -> (label, prob)
    frame_idx = 0

    # For online scaler fallback: accumulate per-track features periodically
    online_feat_cache = []

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_idx += 1
            # YOLO detection on frame
            results = model_yolo.predict(source=frame, imgsz=640, conf=0.35, verbose=False)
            res = results[0]
            dets_for_tracker = []
            if hasattr(res, "boxes") and len(res.boxes) > 0:
                boxes = res.boxes.xyxy.cpu().numpy() if hasattr(res.boxes.xyxy, "cpu") else np.array(res.boxes.xyxy)
                confs = res.boxes.conf.cpu().numpy() if hasattr(res.boxes.conf, "cpu") else np.array(res.boxes.conf)
                clses = res.boxes.cls.cpu().numpy().astype(int) if hasattr(res.boxes.cls, "cpu") else np.array(res.boxes.cls).astype(int)
                for bb, conf, cls in zip(boxes, confs, clses):
                    x1,y1,x2,y2 = bb
                    # keep vehicle classes typical for COCO: car=2,motorbike=3,bus=5,truck=7
                    if int(cls) not in (2,3,5,7):
                        continue
                    wbox = float(x2 - x1)
                    hbox = float(y2 - y1)
                    dets_for_tracker.append(([float(x1), float(y1), wbox, hbox], float(conf), int(cls)))

            tracks = tracker.update_tracks(dets_for_tracker, frame=frame)
            # update buffers and compute per-track features & predictions
            for tr in tracks:
                if not tr.is_confirmed():
                    continue
                tid = int(tr.track_id)
                l,t, r,b = tr.to_ltrb()
                cx = (l + r)/2.0
                cy = (t + b)/2.0
                # attempt to get x_m,y_m if available in detection metadata (we don't have homography here)
                # we will only use pixel coords for relative features if x_m not available
                # create entry
                entry = {"frame": frame_idx, "time_s": frame_idx / fps, "cx_px": float(cx), "cy_px": float(cy)}
                # if tracker provides any custom features (none here), skip
                # approximate speed from pixel displacement in buffer if possible
                buf = history[tid]
                if len(buf) > 0:
                    last = buf[-1]
                    dt = entry["time_s"] - last["time_s"]
                    if dt <= 0: dt = 1.0/fps
                    dx = entry["cx_px"] - last["cx_px"]
                    dy = entry["cy_px"] - last["cy_px"]
                    # pixel speed (px/s), we still use these relative values; RL model was trained on meters but fallback works
                    speed_px_s = math.hypot(dx, dy) / dt
                    entry["speed_m_s"] = speed_px_s  # note: units differ; policy still operates on shape - better to use saved scaler from training
                    # acceleration approximate
                    if "speed_m_s" in last and last["speed_m_s"] is not None:
                        entry["acc_m_s2"] = (entry["speed_m_s"] - last["speed_m_s"]) / dt
                    else:
                        entry["acc_m_s2"] = 0.0
                    # direction estimate using pixel displacement
                    entry["dir_deg"] = math.degrees(math.atan2(dy, dx)) if (dx!=0 or dy!=0) else last.get("dir_deg", 0.0)
                else:
                    entry["speed_m_s"] = 0.0
                    entry["acc_m_s2"] = 0.0
                    entry["dir_deg"] = 0.0
                buf.append(entry)

                # Build feature vector from buffer
                feat = build_feature_from_buffer(buf)
                # store for online scaler accumulation
                online_feat_cache.append(feat)

                # If few frames -> Insufficient label
                if feat["frames_seen"] < MIN_FRAMES_PRED:
                    lbl = "Insufficient"
                    prob = 0.0
                    last_pred[tid] = (lbl, prob)
                    # draw annotation and continue
                    cv2.circle(frame, (int(cx), int(cy)), 6, COLORS[lbl], 2)
                    cv2.putText(frame, f"ID{tid}:{lbl}", (int(cx)+8, int(cy)-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLORS[lbl], 1)
                    continue

                # Prepare feature vector ordered as policy expects
                if use_policy and feat_cols is not None:
                    x_vec = [feat.get(c, 0.0) for c in feat_cols]
                    X_arr = np.array([x_vec], dtype=float)

                    # scale: if scaler exists use it; else fit RobustScaler on current online features (cheap)
                    if scaler is None:
                        # fit scaler using recent cached features (dedupe)
                        try:
                            df_online = pd.DataFrame(online_feat_cache[-300:])  # limit memory
                            cols_to_fit = feat_cols
                            if set(cols_to_fit).issubset(df_online.columns):
                                S = RobustScaler().fit(df_online[cols_to_fit].fillna(0.0).values)
                                Xs = S.transform(X_arr)
                            else:
                                # fallback: no scaler fit possible
                                Xs = X_arr
                        except Exception:
                            Xs = X_arr
                    else:
                        Xs = scaler.transform(X_arr)

                    # model forward
                    try:
                        xt = torch.tensor(Xs, dtype=torch.float32, device=DEVICE)
                        with torch.no_grad():
                            logits = model(xt)
                            probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]
                        idx = int(probs.argmax())
                        label_map = {0:"Aggressive", 1:"Normal", 2:"Cautious"}
                        lbl = label_map.get(idx, "Normal")
                        prob = float(probs[idx])
                        last_pred[tid] = (lbl, prob)
                    except Exception as e:
                        # fallback to heuristic if model fails
                        lbl, prob = "Normal", 0.5
                        last_pred[tid] = (lbl, prob)
                else:
                    # fallback clustering/heuristic: simple rule-based scoring on this single track
                    # score = normalized(max_speed + avg_abs_acc)
                    score = (feat["max_speed_m_s"] + 0.8 * feat["avg_abs_acc_m_s2"])
                    # normalize heuristically
                    if score > 2.0:
                        lbl = "Aggressive"
                        prob = 0.8
                    elif score < 0.2:
                        lbl = "Cautious"
                        prob = 0.7
                    else:
                        lbl = "Normal"
                        prob = 0.6
                    last_pred[tid] = (lbl, prob)

                # Draw annotation
                color = COLORS.get(last_pred[tid][0], (255,255,255))
                cv2.rectangle(frame, (int(l), int(t)), (int(r), int(b)), color, 2)
                text = f"ID{tid} {last_pred[tid][0]} {last_pred[tid][1]:.2f}"
                cv2.putText(frame, text, (int(l), max(0,int(t)-8)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

            # write frame
            writer.write(frame)

            # periodically write predictions CSV (latest snapshot)
            if frame_idx % 30 == 0:
                rows = []
                for tid, (lab, prob) in last_pred.items():
                    rows.append({"track_id": int(tid), "frame": frame_idx, "pred_label": lab, "pred_prob": float(prob)})
                if rows:
                    pd.DataFrame(rows).to_csv(PRED_CSV, index=False)

            # optional small print
            if frame_idx % 100 == 0:
                print(f"Processed frame {frame_idx}, tracked {len(history)} tracks, preds {len(last_pred)}")

    finally:
        cap.release()
        writer.release()
        # final dump of predictions
        rows = []
        for tid, (lab, prob) in last_pred.items():
            rows.append({"track_id": int(tid), "frame": frame_idx, "pred_label": lab, "pred_prob": float(prob)})
        if rows:
            pd.DataFrame(rows).to_csv(PRED_CSV, index=False)
        print("Done. Output video:", OUT_VIDEO)
        print("Final predictions saved to:", PRED_CSV)

if __name__ == "__main__":
    main()
