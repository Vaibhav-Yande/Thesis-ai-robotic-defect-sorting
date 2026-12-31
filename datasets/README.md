# Datasets

Both datasets have the same four classes, in this order: `blow_hole`, `crack`, `no_defect`, `porosity`. Each folder here has its `data.yaml` and eight sample images with labels.

| | YOLOv11 | YOLOv8 |
|---|---|---|
| Release file | `thesis.v8i.yolov11.zip` | `thesis.v2i.yolov8.zip` |
| Roboflow version | [8](https://universe.roboflow.com/abc-vpljx/thesis-oocho/dataset/8) | [2](https://universe.roboflow.com/abc-vpljx/thesis-oocho/dataset/2) |
| Images | 7,338 | 5,453 |
| Train / valid / test | 6,697 / 436 / 205 | 5,453 / – / – |
| Image size | 1536×2048 or 2048×1536 | 640×640 |

## Labelled instances

| Class | YOLOv11 train | YOLOv11 valid | YOLOv11 test | YOLOv8 train |
|---|---|---|---|---|
| blow_hole | 4,270 | 312 | 132 | 4,266 |
| crack | 4,597 | 306 | 127 | 4,074 |
| no_defect | 1,580 | 180 | 103 | 2,430 |
| porosity | 3,512 | 284 | 126 | 3,661 |

Augmentation: horizontal flip, 90° rotations, and random rotation up to ±15°.

## Set up the full data

1. Download the zip from this repository's **Releases** page.
2. Extract it into `datasets/yolov11` or `datasets/yolov8`, so that `train/` sits next to `data.yaml`.

The YOLOv8 export has only a `train` folder. Its `data.yaml` also points to `valid` and `test`, so split off a validation set before training on it.

## Label format

One line per box, with values from 0 to 1 relative to the image size:

```
class x_center y_center width height
```

## Samples

YOLOv8 dataset:

![Labelled samples from the YOLOv8 dataset](../docs/images/dataset-yolov8-samples.jpg)

YOLOv11 dataset:

![Labelled samples from the YOLOv11 dataset](../docs/images/dataset-yolov11-samples.jpg)

License: CC BY 4.0
