import cv2
import numpy as np
import json
import os

VIDEO_PATH = "../input/vehicles.mp4"
OUTPUT_JSON = "../output/scale.json"

# Store clicked points
image_points = []

def click_event(event, x, y, flags, param):
    if event == cv2.EVENT_LBUTTONDOWN:
        image_points.append([x, y])
        cv2.circle(frame, (x, y), 5, (0, 0, 255), -1)
        cv2.imshow("Select 4 Points", frame)

# Load first frame
cap = cv2.VideoCapture(VIDEO_PATH)
ret, frame = cap.read()
cap.release()

if not ret:
    raise RuntimeError("Error reading video")

cv2.imshow("Select 4 Points", frame)
cv2.setMouseCallback("Select 4 Points", click_event)
cv2.waitKey(0)
cv2.destroyAllWindows()

if len(image_points) != 4:
    raise ValueError("You must select exactly 4 points!")

image_points = np.array(image_points, dtype="float32")
print("\nSelected pixel points:", image_points)

# Ask user for real-world rectangle dimensions
width_m = float(input("Enter real-world width in meters (X direction): "))
height_m = float(input("Enter real-world height in meters (Y direction): "))

world_points = np.array([
    [0, 0],
    [width_m, 0],
    [width_m, height_m],
    [0, height_m]
], dtype="float32")

# Compute homography
H, status = cv2.findHomography(image_points, world_points)

# Estimate meters per pixel
px_width = np.linalg.norm(image_points[0] - image_points[1])
meters_per_pixel = width_m / px_width

os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)

scale_data = {
    "homography": H.tolist(),
    "meters_per_pixel": meters_per_pixel
}

with open(OUTPUT_JSON, "w") as f:
    json.dump(scale_data, f, indent=4)

print("\n✅ Homography saved to", OUTPUT_JSON)
print("Homography matrix:\n", H)
print("Meters per pixel:", meters_per_pixel)
