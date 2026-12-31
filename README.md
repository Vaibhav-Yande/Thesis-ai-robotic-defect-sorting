# AI-Powered Robotic Sorting System for Visual Defect Detection

A camera, a YOLO11 model and a 6-axis robot arm that inspect parts for surface defects and sort them into *defective* and *OK* bins.

Master's thesis project by **Vaibhav Yande**, M.Eng. Engineering and Sustainable Technology Management (Industry 4.0: Automation, Robotics & 3D Manufacturing), SRH Berlin University of Applied Sciences, September 2025.

📄 **[Read the short report (PDF)](docs/Thesis_Short_Report.pdf)**

<p align="center">
  <img src="docs/images/robot-setup.jpg" width="480" alt="igus ReBeL robot arm with Schunk gripper, emergency stop and a 3D-printed impeller part">
</p>

## How it works

![Pipeline: dataset, AI model, classification, robot logic, bins](docs/images/system-overview.png)

1. A fixed USB camera films the part.
2. YOLO11s detects `blow_hole`, `crack`, `porosity` or `no_defect`.
3. Any defect above the confidence threshold makes the part **DEFECT**. Otherwise, a `no_defect` detection makes it **GOOD**.
4. The decision must stay the same for 2 seconds before the robot moves.
5. The arm picks up the part and places it on the matching side.

## Detection examples

Model predictions on test images, with confidence scores:

![Predicted boxes for porosity, blow hole, crack and no defect](docs/images/predictions.jpg)

The bottom-left part shows a typical miss: the blow hole on its lower left is not detected.

## Results

YOLO11s, image size 640, batch size 16, trained on a Google Colab Tesla T4. Validation set: 436 images, 1,082 labelled instances. These runs used Roboflow dataset version 7; the version published here is the later version 8, with the same number of validation images.

| Training run | Precision | Recall | mAP@0.50 | mAP@0.50:0.95 |
|---|---|---|---|---|
| 50 epochs | 0.828 | 0.859 | **0.854** | **0.395** |
| **15 epochs (recommended)** | 0.827 | **0.867** | 0.850 | **0.395** |
| 5 epochs | **0.833** | 0.845 | 0.831 | 0.370 |

The thesis recommends the 15-epoch run because it has the highest recall, so it misses the fewest defects. Its results per class:

| Class | Precision | Recall | mAP@0.50 | mAP@0.50:0.95 |
|---|---|---|---|---|
| blow_hole | 0.721 | 0.734 | 0.702 | 0.216 |
| crack | 0.785 | 0.859 | 0.841 | 0.293 |
| no_defect | 0.996 | 1.000 | 0.995 | 0.752 |
| porosity | 0.805 | 0.873 | 0.863 | 0.318 |

<details>
<summary>Curves and confusion matrix (5-epoch run)</summary>

| | |
|---|---|
| ![F1 curve](docs/images/f1-curve.png) | ![Precision-recall curve](docs/images/pr-curve.png) |
| ![Precision curve](docs/images/precision-curve.png) | ![Recall curve](docs/images/recall-curve.png) |
| ![Confusion matrix](docs/images/confusion-matrix.png) | ![Normalized confusion matrix](docs/images/confusion-matrix-normalized.png) |

</details>

## Datasets

The parts are 3D-printed impellers made to imitate casting defects. Images were labelled and augmented in Roboflow.

| Folder | Format | Images | Split (train / valid / test) | Image size | Full download |
|---|---|---|---|---|---|
| [`datasets/yolov11`](datasets/yolov11) | YOLOv11 | 7,338 | 6,697 / 436 / 205 | 1536×2048 or 2048×1536 | 1.8 GB |
| [`datasets/yolov8`](datasets/yolov8) | YOLOv8 | 5,453 | 5,453 / – / – | 640×640 | 185 MB |

This repository holds a few samples of each. The full zip files are on the **Releases** page; see [datasets/README.md](datasets/README.md) for setup.

![Labelled samples from the YOLOv11 dataset](docs/images/dataset-yolov11-samples.jpg)

## Hardware

| Part | Details |
|---|---|
| Robot | igus ReBeL, 6 axes, controlled over CRI (TCP port 3920) |
| Gripper | Schunk two-finger gripper with 3D-printed PETG fingertips |
| Camera | SVPRO 5 MP USB camera, Sony IMX335, 120° field of view |
| Camera stand | Designed in SolidWorks, 3D printed |
| Safety | Emergency stop button |

| Camera stand | Stand CAD | Gripper | Fingertip CAD |
|---|---|---|---|
| ![Camera stand](docs/images/camera-stand.jpg) | ![Camera stand CAD](docs/images/camera-stand-cad.png) | ![Gripper](docs/images/gripper.jpg) | ![Fingertip CAD](docs/images/gripper-fingertip-cad.png) |

## Repository layout

```
├── src/
│   ├── main2.py                 Main program: camera → YOLO → decision → robot
│   ├── main.py                  Variant that prints part positions in mm (no robot)
│   ├── robot_controller_1.py    Robot connection and pick-and-place moves
│   ├── camera/                  ChArUco board and camera calibration
│   ├── detection/               YOLO detector classes
│   └── transformation/          Pixel-to-millimetre homography
├── models/                      Trained weights
├── datasets/                    Samples and dataset setup
├── docs/
│   ├── Thesis_Short_Report.pdf  Short report with images and code
│   └── images/                  Figures
└── LICENSE                      AGPL-3.0
```

| Weights | Training run |
|---|---|
| `new_best.pt` | 50 epochs on an earlier dataset version; default in `main.py` and `main2.py` |
| `new_best3.pt` | 50 epochs |
| `new_best4.pt` | 15 epochs, recommended in the thesis |

## Installation

Developed with Python 3.11.

```bash
pip install -r requirements.txt
```

## Usage

Try the camera and model without the robot:

```bash
cd src
python main.py
```

Run the full sorting system:

```bash
cd src
python main2.py
```

Press `q` to quit. Before running `main2.py`:

- Set the robot's IP address in `robot_controller_1.py` (default `192.168.3.11`).
- The robot controller needs the gripper programs `GripperOpen.xml` and `GripperClose.xml`. They are not in this repository.
- Set `CAM_INDEX`, `CONF_THRESH`, `DEVICE` or `WEIGHTS_PATH` at the top of `main2.py` if needed.

> **Warning:** `main2.py` moves a real robot. The joint positions are fixed for the original cell. Check every position at low speed for your own setup, keep the area clear and stay within reach of the emergency stop.

## Training

After setting up the [YOLOv11 dataset](datasets/README.md), run from the repository root:

```bash
yolo task=detect mode=train data=datasets/yolov11/data.yaml model=yolo11s.pt epochs=50 imgsz=640
```

## Limitations

- Blow holes are the weakest class (recall 0.734).
- The images show 3D-printed impellers, so real castings would need new data.
- The metrics are from the validation set. Test-set metrics and robot cycle times are not reported.
- The robot picks from one fixed position. The coordinate conversion in `main.py` is not connected to the robot.

## Citation

```bibtex
@mastersthesis{yande2025defectsorting,
  author = {Yande, Vaibhav},
  title  = {AI-Powered Robotic Sorting System for Visual Defect Detection in Industrial Manufacturing},
  school = {SRH Berlin University of Applied Sciences},
  year   = {2025}
}
```

## License

Copyright (C) 2025 Vaibhav Yande

- **Code and trained models:** [AGPL-3.0](LICENSE), the same license as [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which this project uses.
- **Datasets:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
