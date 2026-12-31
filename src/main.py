from detection.object_detector import ObjectDetector
from transformation.coordinate_transform import CoordinateTransformer
import cv2
from pathlib import Path

# Load YOLO detector
detector = ObjectDetector(
    model_path=str(Path(__file__).resolve().parent.parent / "models" / "new_best.pt")
)

# Load homography
transformer = CoordinateTransformer()
transformer.load_homography()

# Open camera
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise RuntimeError("Cannot open camera")

while True:
    ret, frame = cap.read()
    if not ret:
        print("[WARN] Failed to grab frame")
        continue

    # Detect objects
    detections = detector.detect_objects(frame)

    # Process each detection
    for det in detections:
        cls = det["class_name"]
        conf = det["confidence"]
        x1, y1, x2, y2 = det["bbox"]
        cx = int((x1 + x2) / 2)
        cy = int((y1 + y2) / 2)

        # Convert pixel → world
        world_coords = transformer.pixel_to_world((cx, cy))
        print(f"[INFO] {cls} detected at (pixels): ({cx},{cy}) → (mm): {world_coords}")

        # Convert world → robot frame (with offset)
        robot_coords = transformer.pixel_to_robot((cx, cy), offset=(100, 50), table_height=30)
        print(f"[ROBOT] Move {cls} to {robot_coords}")

    # Draw detections
    frame = detector.draw_detections(frame, detections)
    cv2.imshow("Detections", frame)

    # Exit loop on 'q' key
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()