# transformation/calibrate_homography.py
"""
Click 4 reference points in the image (corners of your A4 sheet or known square),
map them to real-world coordinates, and save homography to .npy file.
"""

import cv2
import numpy as np
from pathlib import Path

H_FILE = Path(__file__).parent / "homography.npy"

clicked_points = []

def mouse_callback(event, x, y, flags, param):
    global clicked_points
    if event == cv2.EVENT_LBUTTONDOWN:
        clicked_points.append((x, y))
        print(f"Clicked: ({x}, {y})")

def main():
    global clicked_points
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Could not open camera")
        return

    cv2.namedWindow("Calibration")
    cv2.setMouseCallback("Calibration", mouse_callback)

    print("Click 4 corners of your calibration object (e.g. A4 sheet) in order: "
          "top-left, top-right, bottom-right, bottom-left.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        for p in clicked_points:
            cv2.circle(frame, p, 5, (0, 0, 255), -1)
        cv2.imshow("Calibration", frame)

        if len(clicked_points) >= 4:
            break
        if cv2.waitKey(1) & 0xFF == 27:  # ESC to quit
            return

    cap.release()
    cv2.destroyAllWindows()

    if len(clicked_points) != 4:
        print("❌ Need exactly 4 points")
        return

    # Pixel coordinates from clicks
    pts_img = np.array(clicked_points, dtype=np.float32)

    # Real-world coordinates (example: A4 sheet 210x297 mm)
    # Adjust this if you’re using a different reference object
    pts_world = np.array([
        [0.0, 0.0],       # top-left
        [210.0, 0.0],     # top-right (mm)
        [210.0, 297.0],   # bottom-right (mm)
        [0.0, 297.0],     # bottom-left (mm)
    ], dtype=np.float32)

    # Compute homography
    H, mask = cv2.findHomography(pts_img, pts_world)
    print("\nComputed homography:\n", H)

    # Save to file
    np.save(str(H_FILE), H)
    print(f"✅ Homography saved to {H_FILE}")

if __name__ == "__main__":
    main()
