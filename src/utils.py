import json
import numpy as np
import cv2

def load_homography(path):
    with open(path, "r") as f:
        data = json.load(f)
    H = np.array(data["homography"])
    meters_per_pixel = data["meters_per_pixel"]
    return H, meters_per_pixel

def apply_homography(H, pts):
    pts = np.array(pts, dtype="float32").reshape(-1, 1, 2)
    dst = cv2.perspectiveTransform(pts, H)
    return dst.reshape(-1, 2)
