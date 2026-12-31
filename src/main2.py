 
import cv2
import time
from pathlib import Path
from ultralytics import YOLO  # YOLOv11
from robot_controller_1 import RobotController

# ---------------- Config ----------------
WEIGHTS_PATH = str(Path(__file__).resolve().parent.parent / "models" / "new_best.pt")  # update if needed
CONF_THRESH = 0.20           # adjust as needed
CONFIRMATION_DELAY = 2.0     # seconds same decision must persist before action
COOLDOWN_SECONDS = 3.0       # seconds between repeated triggers
CAM_INDEX = 0                # change if your webcam is at index 1
IMG_SIZE = 720               # inference size
DEVICE = "cpu"               # or "cuda" if you have GPU set up


# Your trained YOLOv11 classes
DEFECT_CLASSES = {"porosity", "crack", "blow_hole"}  # => Task 1
GOOD_CLASS = "no_defect"                             # => Task 2

# --- Helpers ---
def decide_part(outcomes):
    """
    outcomes: list of (classname:str, conf:float)
    Returns: 'DEFECT', 'GOOD', or None if unsure
    """
    defect_found = any(c in DEFECT_CLASSES and conf >= CONF_THRESH for c, conf in outcomes)
    good_found   = any(c == GOOD_CLASS and conf >= CONF_THRESH for c, conf in outcomes)

    if defect_found:
        return "DEFECT"
    if good_found:
        return "GOOD"
    return None

# --- Robot ---
robot = RobotController()

def run_task_for_decision(decision: str):
    if decision == "DEFECT":
        print("→ DEFECT detected: running Task 1 (reject/sort).")
        robot.run_task_1()
    elif decision == "GOOD":
        print("→ GOOD part: running Task 2 (accept).")
        robot.run_task_2()
    else:
        print("No task mapped for decision:", decision)

# --- Load Model ---
print("📦 Loading YOLOv11 model…")
model = YOLO(WEIGHTS_PATH)
model.to(DEVICE)
labels = model.names  # dict or list

def class_name_from_idx(idx: int) -> str:
    return labels[idx] if not isinstance(labels, dict) else labels.get(idx, str(idx))

# --- Camera ---
cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_ANY)
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
if not cap.isOpened():
    print(f"Could not open camera at index {CAM_INDEX}.")
    raise SystemExit(1)

# --- State for confirmation/cooldown ---
pending_decision = None
pending_start = None
last_fired_decision = None
last_fire_time = 0.0

print("✅ Running. Press 'q' to quit.")
try:
    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to capture frame.")
            break

        # Inference
        results = model.predict(
            source=frame,
            conf=0.001,         # let model output everything; we filter manually
            imgsz=IMG_SIZE,
            verbose=False,
            device=DEVICE
        )
        result = results[0]
        det = result.boxes  # Boxes object

        # Collect outcomes for current frame
        outcomes = []  # list of (classname, conf)
        object_count = 0

        if det is not None and len(det) > 0:
            xyxy = det.xyxy.cpu().numpy()
            confs = det.conf.cpu().numpy()
            classes = det.cls.cpu().numpy().astype(int)

            for i in range(len(classes)):
                name = class_name_from_idx(classes[i])
                conf = float(confs[i])

                if conf >= CONF_THRESH:
                    object_count += 1
                    outcomes.append((name, conf))

                    # draw box/label
                    x1, y1, x2, y2 = map(int, xyxy[i])
                    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(frame, f"{name}: {int(conf*100)}%",
                                (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

        # Decide GOOD/DEFECT for this frame
        frame_decision = decide_part(outcomes)

        # Show current decision
        if frame_decision is not None:
            color = (255, 0, 0) if frame_decision == "DEFECT" else (0, 200, 255)
            cv2.putText(frame, f"Detected: {frame_decision}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

            # Confirmation logic (require stable same decision for CONFIRMATION_DELAY)
            if pending_decision != frame_decision:
                pending_decision = frame_decision
                pending_start = time.time()
                cv2.putText(frame, "Confirming...", (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            else:
                elapsed = time.time() - (pending_start or time.time())
                if elapsed >= CONFIRMATION_DELAY:
                    now = time.time()
                    if (frame_decision != last_fired_decision) or (now - last_fire_time >= COOLDOWN_SECONDS):
                        run_task_for_decision(frame_decision)
                        last_fired_decision = frame_decision
                        last_fire_time = now
                    pending_decision = None
                    pending_start = None
                else:
                    remaining = int(CONFIRMATION_DELAY - elapsed + 0.99)
                    cv2.putText(frame, f"Executing in: {remaining}s", (20, 80),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
        else:
            pending_decision = None
            pending_start = None

        # Object count overlay
        cv2.putText(frame, f"Objects ≥{int(CONF_THRESH*100)}%: {object_count}",
                    (10, frame.shape[0]-20), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)

        cv2.imshow("Surface Defect Inspection (YOLOv11)", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            print("Exiting…")
            break

finally:
    cap.release()
    cv2.destroyAllWindows()
