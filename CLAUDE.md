# Project Context for Claude

## Project Overview
**CarcassonneTileDetection** - YOLOv8-nano OBB (oriented bounding box) object detection model for localizing Carcassonne board game tiles in photographs.

**Purpose:** Train a single-class ("tile") detector on Windows with NVIDIA GPU, export to CoreML for iOS deployment.

**Scope:** Tile localization only. Classification handled by separate MobileNetV2 pipeline.

## Current Status
- ✅ Repository initialized with git
- ✅ OBB dataset preparation script implemented (`scripts/prepare_dataset.py`)
- ✅ OBB training script implemented (`scripts/train.py`)
- ✅ OBB evaluation script implemented (`scripts/evaluate.py`)
- ✅ CoreML export script implemented (`scripts/export_coreml.py`)
- ⏳ **Next:** Expand dataset size and improve generalization

## Key Technical Details

### Training Platform
- Windows PC with NVIDIA GPU (RTX 3080 recommended)
- Python 3.11, CUDA 11.8/12.x, cuDNN 8.x
- YOLOv8-nano OBB model (Ultralytics, `yolov8n-obb.pt`)

### Deployment Platform
- iOS via CoreML
- Input: 640×640 RGB image
- Output: detections with confidence; model is trained using OBB labels

### Dataset Structure
```
data/
├── raw/boards/          # Original photos (300-500 images)
├── annotated/           # YOLO OBB annotations
│   ├── images/
│   └── labels/          # .txt files (class_id x1 y1 x2 y2 x3 y3 x4 y4)
└── dataset/             # Split 70/15/15 (train/val/test)
    ├── train/{images,labels}
    ├── val/{images,labels}
    └── test/{images,labels}
```

### Training Target
- Single class: "tile" (class index: 0)
- Target mAP50: >0.85
- Model size: <10MB (FP16)

## Important Decisions

### Licensing
- **Repository:** MIT License (Copyright 2025 Peterror)
- **Ultralytics:** AGPL-3.0 applies to training code only
- **Model weights:** Not covered by AGPL (output data)
- **iOS app:** No AGPL obligations (uses CoreML only)

### Photography Guidelines
- 300-500 images of real game boards
- Vary: game stages (early/mid/late), lighting, surfaces, angles (30-70°)
- Minimum 1920×1080 resolution
- Surface mix: 40% wood table, 30% floor, 30% white surface

### Annotation Tool
- Label Studio (local) or LabelImg
- Single class: "tile"
- Tight oriented boxes around each tile
- Skip tiles <50% visible at frame edges
- YOLO OBB format: normalized corner coordinates (8 values per object)

## Workflow Pipeline

```
AR Pipeline → [Tile Detection] → Classification
                    ↓
            DetectedTile struct
            - corners: 4 points (or derived axis-aligned CGRect)
            - confidence: Float
            - id: UUID
```

## Key Scripts

1. **scripts/prepare_dataset.py** - Validate YOLO OBB labels and split data (70/15/15), symlink/copy into `data/dataset`
2. **scripts/train.py** - Train YOLOv8-nano OBB (`yolov8n-obb.pt`) to `runs/obb/train*`
3. **scripts/evaluate.py** - Evaluate on test split and create visualizations in `runs/obb/evaluate`
4. **scripts/export_coreml.py** - Export trained model to CoreML (`models/CarcassonneTileDetector.mlpackage`)

## Training Configuration

- Model: yolov8n-obb.pt (pretrained)
- Epochs: 100
- Image size: 640×640
- Batch size: 16
- Early stopping: patience=20
- Augmentation: HSV, rotation, translation, scale, flip, mosaic, mixup (see `scripts/train.py`)

## Dataset Config Location
`configs/dataset.yaml` - Points to `data/dataset/` with train/val/test splits

## Detailed Documentation
See **TILE_DETECTION_PLAN.md** for complete implementation guide including:
- Detailed setup instructions
- OBB annotation and dataset preparation notes
- Script-by-script behavior and output paths
- Evaluation and export workflow
