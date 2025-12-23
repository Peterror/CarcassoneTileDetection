# Project Context for Claude

## Project Overview
**CarcassonneTileDetection** - YOLOv8-nano object detection model for localizing Carcassonne board game tiles in photographs.

**Purpose:** Train a single-class ("tile") detector on Windows with NVIDIA GPU, export to CoreML for iOS deployment.

**Scope:** Tile localization only. Classification handled by separate MobileNetV2 pipeline.

## Current Status
- ✅ Repository initialized with git
- ✅ Directory structure created
- ✅ Dependencies specified (requirements.txt)
- ✅ Configuration files ready (configs/dataset.yaml)
- ⏳ **Next:** Data collection (300-500 board photographs)

## Key Technical Details

### Training Platform
- Windows PC with NVIDIA GPU (RTX 3080 recommended)
- Python 3.11, CUDA 11.8/12.x, cuDNN 8.x
- YOLOv8-nano model (Ultralytics)

### Deployment Platform
- iOS via CoreML
- Input: 640×640 RGB image
- Output: Bounding boxes + confidence scores

### Dataset Structure
```
data/
├── raw/boards/          # Original photos (300-500 images)
├── annotated/           # YOLO format annotations
│   ├── images/
│   └── labels/          # .txt files (class_id center_x center_y width height)
└── dataset/             # Split 70/15/15 (train/val/test)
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
- Tight bounding boxes (~2-5px padding)
- Skip tiles <50% visible at frame edges
- YOLO format: normalized center coordinates + dimensions

## Workflow Pipeline

```
AR Pipeline → [Tile Detection] → Classification
                    ↓
            DetectedTile struct
            - boundingBox: CGRect
            - confidence: Float
            - id: UUID
```

## Key Scripts (To Be Created)

1. **scripts/prepare_dataset.py** - Split annotated data (70/15/15)
2. **scripts/train.py** - Train YOLOv8-nano (100 epochs, batch=16)
3. **scripts/evaluate.py** - Evaluate on test set, visualize predictions
4. **scripts/export_coreml.py** - Export to CoreML with NMS, FP16

## Training Configuration

- Model: yolov8n.pt (pretrained)
- Epochs: 100
- Image size: 640×640
- Batch size: 16
- Early stopping: patience=20
- Augmentation: HSV, rotation, translation, scale, flip, mosaic, mixup

## Dataset Config Location
`configs/dataset.yaml` - Points to `data/dataset/` with train/val/test splits

## Detailed Documentation
See **TILE_DETECTION_PLAN.md** for complete implementation guide including:
- Detailed setup instructions
- Annotation guidelines with visual examples
- Training parameter explanations
- Troubleshooting guide
- Complete phase checklist
