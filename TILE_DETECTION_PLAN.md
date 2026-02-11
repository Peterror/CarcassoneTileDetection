# Tile Detection Pipeline Plan (Implementation-Aligned)

## Overview

This document reflects the **current implementation** in this repository.

- Task: single-class tile localization (`tile`, class id `0`)
- Model type: **YOLOv8 OBB** (`yolov8n-obb.pt`)
- Label format: **YOLO OBB** (normalized 4-corner coordinates)
- Target deployment: iOS via CoreML

Classification of tile content is handled by a separate pipeline.

---

## 1. Environment Setup

### 1.1 Training Environment (Windows + NVIDIA GPU)

Prerequisites:
- Python 3.10+ (3.11 recommended)
- CUDA 11.8 or 12.x
- cuDNN 8.x

Install:

```bash
python -m venv yolo_env
yolo_env\Scripts\activate

# Install torch with matching CUDA build
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Project dependencies
pip install -r requirements.txt
```

GPU check:

```python
import torch
print(torch.cuda.is_available())
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
```

---

## 2. Dataset and Annotation Format

## 2.1 Repository Data Layout

```text
data/
├── raw/boards/                  # Raw photos
├── annotated/
│   ├── images/                  # Annotated images
│   └── labels/                  # YOLO OBB labels (.txt)
└── dataset/
    ├── train/{images,labels}
    ├── val/{images,labels}
    └── test/{images,labels}
```

## 2.2 YOLO OBB Label Format

Each annotation line must have 9 values:

```text
class_id x1 y1 x2 y2 x3 y3 x4 y4
```

Rules used by `scripts/prepare_dataset.py`:
- `class_id` must be `0`
- Coordinates must be normalized in `[0, 1]`
- Each image should have a matching label file

Example:

```text
0 0.3730 0.0900 0.4765 0.0821 0.4849 0.1904 0.3814 0.1983
```

---

## 3. Dataset Preparation Script

Script: `scripts/prepare_dataset.py`

What it does:
- Reads `data/annotated/images` and `data/annotated/labels`
- Validates image-label pairing
- Validates OBB line format (9 fields)
- Splits data by fixed ratios: train `70%`, val `15%`, test `15%`
- Uses fixed random seed `42` for reproducible split
- Creates symlinks into `data/dataset/...`
- Falls back to file copy if symlink privileges are unavailable (common on Windows)

Run:

```bash
python scripts/prepare_dataset.py
```

---

## 4. Training Script

Script: `scripts/train.py`

Current training configuration in code:
- Model: `yolov8n-obb.pt`
- Data config: `configs/dataset.yaml`
- Epochs: `100`
- Batch: `16`
- Image size: `640`
- Device: `0` (GPU)
- Patience: `20`
- Optimizer: `AdamW`
- Learning rates: `lr0=0.01`, `lrf=0.01`

Augmentation configured in script:
- `hsv_h=0.015`, `hsv_s=0.7`, `hsv_v=0.4`
- `degrees=10.0`, `translate=0.1`, `scale=0.5`
- `fliplr=0.5`, `mosaic=1.0`, `mixup=0.1`

Output location:
- Project: `runs/obb`
- Run name base: `train` (Ultralytics creates `train`, `train2`, `train3`, ...)

Run:

```bash
python scripts/train.py
```

Main artifacts:
- `runs/obb/train*/weights/best.pt`
- `runs/obb/train*/weights/last.pt`
- `runs/obb/train*/results.csv`
- `runs/obb/train*/results.png`

---

## 5. Evaluation Script

Script: `scripts/evaluate.py`

Behavior:
- Default model path: `runs/obb/train/weights/best.pt`
- If missing, auto-discovers latest valid `runs/obb/train*/weights/best.pt`
- Evaluates using dataset `split='test'`
- Saves evaluation outputs to `runs/obb/evaluate`
- Generates prediction visualizations in `runs/obb/evaluate/visualizations`
- Runs a local inference-time benchmark on a dummy image

Run:

```bash
python scripts/evaluate.py
# or
python scripts/evaluate.py runs/obb/train4/weights/best.pt
```

Key output files:
- `runs/obb/evaluate/metrics.txt`
- `runs/obb/evaluate/predictions.json`
- `runs/obb/evaluate/confusion_matrix.png`
- `runs/obb/evaluate/BoxPR_curve.png`
- `runs/obb/evaluate/visualizations/pred_*.png`

---

## 6. CoreML Export Script

Script: `scripts/export_coreml.py`

Behavior:
- Default model path: `runs/obb/train/weights/best.pt`
- Falls back to latest `runs/obb/train*/weights/best.pt` if needed
- Export settings:
  - `format='coreml'`
  - `imgsz=640`
  - `half=True` (FP16)
  - `nms=True`
  - `batch=1`
- Moves exported package to:
  - `models/CarcassonneTileDetector.mlpackage`
- Writes metadata:
  - `models/CarcassonneTileDetector_info.txt`

Run:

```bash
python scripts/export_coreml.py
# or
python scripts/export_coreml.py runs/obb/train4/weights/best.pt
```

---

## 7. iOS Interface Notes

The training/evaluation pipeline is OBB-based. In Python, predictions are handled through `result.obb` and can be represented as 4-corner polygons.

A practical app-side representation is:

```swift
struct DetectedTile {
    let corners: [CGPoint]   // 4 points, clockwise order
    let confidence: Float
    let id: UUID

    // Optional convenience for existing AABB-based code paths
    var boundingBox: CGRect {
        let xs = corners.map { $0.x }
        let ys = corners.map { $0.y }
        return CGRect(
            x: xs.min() ?? 0,
            y: ys.min() ?? 0,
            width: (xs.max() ?? 0) - (xs.min() ?? 0),
            height: (ys.max() ?? 0) - (ys.min() ?? 0)
        )
    }
}
```

---

## 8. Troubleshooting

Training:
- CUDA OOM: reduce batch size (for example, `16 -> 8`)
- Poor generalization with high train metrics: increase dataset diversity/size
- No dataset found: verify `configs/dataset.yaml` points to populated `data/dataset`

Dataset prep:
- Symlink errors on Windows: run elevated terminal or allow copy fallback
- Format warnings: ensure labels use OBB format with exactly 9 values per line

Export:
- CoreML export issues: update `coremltools` and verify model path exists
- Oversized package: keep FP16 and consider smaller backbone

---

## 9. Licensing Note

- Repository license: MIT
- Training code uses Ultralytics (AGPL-3.0)
- Exported model artifacts are deployment outputs used via CoreML in iOS

---

Document status: aligned with current scripts in `scripts/`.
