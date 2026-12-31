# detection/object_detector.py

from pathlib import Path

import cv2
from ultralytics import YOLO

MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


class ObjectDetector:
    def __init__(self, model_path: str = str(MODELS_DIR / "new_best.pt"), conf_threshold: float = 0.26, device: str = "cpu"):
        """
        Initialize YOLO object detector for 4 classes:
        ['blow_hole', 'crack', 'no_defect', 'porosity'].

        Args:
            model_path (str): Path to trained YOLO model (best.pt).
            conf_threshold (float): Confidence threshold for detections.
            device (str): "cpu" or "cuda" (if GPU is available, e.g., "cuda:0").
        """
        # Load your trained model
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        self.device = device

        # Expected class names (index order must match training)
        self.expected_names = {
            0: "blow_hole",
            1: "crack",
            2: "no_defect",
            3: "porosity",
        }

        # If the model already has names, prefer those; otherwise fall back to expected
        # (Helps avoid a mismatch if your best.pt embeds correct names/order)
        try:
            if hasattr(self.model, "names") and isinstance(self.model.names, dict) and len(self.model.names) == 4:
                self.class_names = {int(k): str(v) for k, v in self.model.names.items()}
            else:
                self.class_names = self.expected_names
        except Exception:
            self.class_names = self.expected_names

        # Colors per class for drawing (BGR)
        self.colors = {
            "porosity": (0, 255, 0),
            "crack": (0, 165, 255),
            "blow_hole": (255, 0, 0),
            "no_defect": (200, 200, 200),
        }

    def detect_objects(self, frame):
        """
        Run object detection on a single frame.

        Args:
            frame (numpy.ndarray): Input image (BGR format from OpenCV).

        Returns:
            list[dict]: Each detection:
                {
                    "class_id": int,
                    "class_name": str,
                    "confidence": float,
                    "bbox": (x1, y1, x2, y2)  # pixel ints
                }
        """
        detections = []

        # YOLO inference
        results = self.model.predict(
            frame,
            conf=self.conf_threshold,
            device=self.device,
            verbose=False
        )

        for r in results:
            if not hasattr(r, "boxes") or r.boxes is None:
                continue

            for box in r.boxes:
                # class, confidence
                class_id = int(box.cls[0].item()) if box.cls is not None else -1
                confidence = float(box.conf[0].item()) if box.conf is not None else 0.0

                # xyxy bbox
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)

                # class name (safe lookup)
                class_name = self.class_names.get(class_id, f"class_{class_id}")

                detections.append({
                    "class_id": class_id,
                    "class_name": class_name,
                    "confidence": confidence,
                    "bbox": (x1, y1, x2, y2)
                })

        return detections

    def draw_detections(self, frame, detections):
        """
        Draw bounding boxes + labels on the frame.

        Args:
            frame (numpy.ndarray): Input image.
            detections (list): List from detect_objects().
        """
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            class_name = det["class_name"]
            conf = det["confidence"]
            color = self.colors.get(class_name, (0, 255, 0))

            # Draw rectangle
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            # Label text
            label = f"{class_name} {conf:.2f}"

            # Text background
            (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)

            # Put text
            cv2.putText(frame, label, (x1 + 2, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        return frame
