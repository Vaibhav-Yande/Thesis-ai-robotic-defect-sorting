from pathlib import Path

import cv2
from ultralytics import YOLO

# Your custom classes (must match training order)
CLASS_NAMES = ["blow_hole", "crack", "no_defect", "porosity"]

class DefectDetector:
    def __init__(self, model_path: str = str(Path(__file__).resolve().parents[2] / "models" / "new_best3.pt")):
        """

        Initialize the detector with the trained YOLO model.

        Args:
            model_path (str): Path to your trained weights.
                              Prefer relative paths like 'models/best.pt'.
        """
        self.model = YOLO(model_path)

    def run_detection(self, camera_index: int = 1, conf_threshold: float = 0.25):
        """
        Run real-time detection from a webcam and draw custom bounding boxes
        with class names and confidence values. Press ESC to quit.

        Args:
            camera_index (int): Index of the webcam (0 = default).
            conf_threshold (float): Confidence threshold for predictions.
        """
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

        if not cap.isOpened():
            raise RuntimeError(
                "Could not open webcam. Try camera_index=0/1/2, "
                "close other apps using the camera, and check Windows Camera privacy settings."
            )

        # Optional: set resolution
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

        font = cv2.FONT_HERSHEY_SIMPLEX

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            # Run inference
            result = self.model(frame, conf=conf_threshold, verbose=False)[0]

            boxes = getattr(result, "boxes", None)
            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                confs = boxes.conf.cpu().numpy()
                cls_ids = boxes.cls.cpu().numpy().astype(int)

                for (x1, y1, x2, y2), conf, cls_id in zip(xyxy, confs, cls_ids):
                    x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                    # Draw bounding box
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)

                    # Class name + confidence
                    class_name = CLASS_NAMES[cls_id] if 0 <= cls_id < len(CLASS_NAMES) else f"class {cls_id}"
                    label = f"{class_name}: {conf*100:.1f}%"

                    (tw, th), _ = cv2.getTextSize(label, font, 0.6, 2)
                    cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 6, y1), (0, 255, 255), -1)
                    cv2.putText(frame, label, (x1 + 3, y1 - 5), font, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

            cv2.imshow("Defect Detection (class + confidence)", frame)

            # Exit on ESC
            if (cv2.waitKey(1) & 0xFF) == 27:
                break

        cap.release()
        cv2.destroyAllWindows()
