import cv2
import os
import csv
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
from utils import load_homography, apply_homography

VIDEO_PATH = "../input/vehicles.mp4"
OUTPUT_VIDEO = "../output/output_video.mp4"
OUTPUT_CSV = "../output/intermediate.csv"
SCALE_JSON = "../output/scale.json"

# Load YOLOv8
model = YOLO("yolov8n.pt")  # can use yolov8s/m/l for better accuracy

# Init DeepSORT
tracker = DeepSort(max_age=30)

# Load homography if available
H, meters_per_pixel = load_homography(SCALE_JSON)

cap = cv2.VideoCapture(VIDEO_PATH)
fps = cap.get(cv2.CAP_PROP_FPS)
frame_w = int(cap.get(3))
frame_h = int(cap.get(4))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(OUTPUT_VIDEO, fourcc, fps, (frame_w, frame_h))

os.makedirs(os.path.dirname(OUTPUT_CSV), exist_ok=True)
csvfile = open(OUTPUT_CSV, "w", newline="")
csvwriter = csv.writer(csvfile)
csvwriter.writerow(["frame", "time_s", "track_id", 
                    "cx_px", "cy_px", "x_m", "y_m", 
                    "speed_m_s", "acc_m_s2", "dir_deg"])

track_hist = {}

frame_id = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame, conf=0.4)
    detections = []

    for r in results:
        for box in r.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = float(box.conf[0])
            cls = int(box.cls[0])
            if cls in [2, 3, 5, 7]:  # car, motorcycle, bus, truck
                detections.append(([x1, y1, x2, y2], conf, cls))

    tracks = tracker.update_tracks(detections, frame=frame)

    for t in tracks:
        if not t.is_confirmed():
            continue
        tid = t.track_id
        l, t_, r, b = t.to_ltrb()
        cx = (l + r) / 2
        cy = b

        # Apply homography
        x_m, y_m = None, None
        if H is not None:
            p = apply_homography(H, [(cx, cy)])[0]
            x_m, y_m = p * meters_per_pixel

        # Compute speed, acc, direction
        speed, acc, direction = None, None, None
        if tid in track_hist and x_m is not None:
            prev = track_hist[tid]
            dt = 1.0 / fps
            dx, dy = x_m - prev["x"], y_m - prev["y"]
            vx, vy = dx / dt, dy / dt
            speed = np.sqrt(vx**2 + vy**2)
            if prev["speed"] is not None:
                acc = (speed - prev["speed"]) / dt
            direction = np.degrees(np.arctan2(dy, dx))

        track_hist[tid] = {"x": x_m, "y": y_m, "speed": speed}

        # Save CSV
        csvwriter.writerow([frame_id, frame_id/fps, tid, cx, cy, 
                            x_m, y_m, speed, acc, direction])

        # Draw
        cv2.rectangle(frame, (int(l), int(t_)), (int(r), int(b)), (0, 255, 0), 2)
        cv2.putText(frame, f"ID {tid} {speed:.2f} m/s" if speed else f"ID {tid}",
                    (int(l), int(t_)-5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

    out.write(frame)
    frame_id += 1
    cv2.imshow("Tracking", frame)
    if cv2.waitKey(1) == 27:
        break

cap.release()
out.release()
csvfile.close()
cv2.destroyAllWindows()

print("✅ Done! Output video + CSV saved in ../output/")
