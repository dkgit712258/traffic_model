# src/annotate_behavior_video.py
"""
Overlay predicted behavior labels on original traffic video frames.

Inputs:
 - ../input/traffic_video.mp4        (your video)
 - ../output/intermediate.csv        (per-frame detections)
 - ../output/behavior_predictions_on_intermediate.csv (per-track labels)

Output:
 - ../output/annotated_behavior.mp4
"""
import os
import cv2
import pandas as pd
import numpy as np

VIDEO_IN = "../input/vehicles.mp4"
INTERMEDIATE = "../output/intermediate.csv"
PRED_CSV = "../output/behavior_predictions_on_intermediate.csv"
VIDEO_OUT = "../output/annotated_behavior.mp4"
FPS_DEFAULT = 25.0

# color mapping
COLORS = {
    "Aggressive": (0, 0, 255),    # red
    "Normal": (0, 255, 255),      # yellow
    "Cautious": (0, 255, 0),      # green
    "Insufficient": (200, 200, 200) # gray
}

# -----------------
def load_data():
    if not os.path.exists(INTERMEDIATE):
        raise FileNotFoundError("Intermediate CSV missing.")
    inter = pd.read_csv(INTERMEDIATE)
    if "frame" not in inter.columns:
        if "frame_id" in inter.columns:
            inter.rename(columns={"frame_id": "frame"}, inplace=True)
        else:
            raise RuntimeError("No frame/frame_id column in intermediate.csv")
    inter["frame"] = inter["frame"].astype(int)

    preds = pd.read_csv(PRED_CSV)
    if "track_id" not in preds.columns or "pred_label" not in preds.columns:
        raise RuntimeError("Predictions CSV missing track_id/pred_label columns.")

    label_map = dict(zip(preds["track_id"], preds["pred_label"]))
    inter["pred_label"] = inter["track_id"].map(label_map)
    return inter

# -----------------
def draw_annotations(frame, frame_data):
    """
    Draw each vehicle’s center position and label text.
    """
    for _, row in frame_data.iterrows():
        tid = int(row["track_id"])
        label = str(row.get("pred_label", ""))
        cx = int(row.get("cx_px", 0))
        cy = int(row.get("cy_px", 0))
        color = COLORS.get(label, (255, 255, 255))
        # draw circle or small box
        cv2.circle(frame, (cx, cy), 6, color, 2)
        text = f"ID {tid}: {label}"
        cv2.putText(frame, text, (cx + 10, cy - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
    return frame

# -----------------
def main():
    inter = load_data()
    print("Loaded intermediate detections:", len(inter))
    if not os.path.exists(VIDEO_IN):
        raise FileNotFoundError(f"{VIDEO_IN} not found.")

    cap = cv2.VideoCapture(VIDEO_IN)
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps > 200:
        fps = FPS_DEFAULT
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"Video: {w}x{h}, {fps:.2f} fps, {total_frames} frames")

    os.makedirs(os.path.dirname(VIDEO_OUT), exist_ok=True)
    out = cv2.VideoWriter(
        VIDEO_OUT, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)
    )

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        f_data = inter[inter["frame"] == frame_idx]
        if len(f_data) > 0:
            frame = draw_annotations(frame, f_data)
        out.write(frame)
        if frame_idx % 50 == 0:
            print(f"Processed {frame_idx}/{total_frames} frames...")

    cap.release()
    out.release()
    print(f"✅ Annotated video saved to {VIDEO_OUT}")

if __name__ == "__main__":
    main()
