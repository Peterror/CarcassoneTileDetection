# Carcassonne Tile Detection

A YOLOv8-nano based tile detection model for identifying Carcassonne game tiles in board photographs. This project enables AR-assisted tile classification for the Carcassonne board game on iOS.

## Overview

This repository contains the complete workflow for:
- Training a YOLOv8-nano object detection model to localize tiles
- Exporting the model to CoreML for iOS deployment
- Evaluating model performance on real board photographs

**Scope:** Tile localization only (single class: "tile"). Classification of tile types is handled by a separate MobileNetV2 pipeline.

**Target Platform:** Windows (training with NVIDIA GPU) → iOS (deployment via CoreML)

## Project Structure

```
CarcassonneTileDetection/
├── data/
│   ├── raw/                      # Original photographs
│   │   └── boards/               # Complete/partial board photos
│   ├── annotated/                # Images with annotations
│   │   ├── images/
│   │   └── labels/               # YOLO format .txt files
│   └── dataset/                  # Final split dataset
│       ├── train/
│       │   ├── images/
│       │   └── labels/
│       ├── val/
│       │   ├── images/
│       │   └── labels/
│       └── test/
│           ├── images/
│           └── labels/
├── models/
│   ├── weights/                  # Training checkpoints
│   └── export/                   # CoreML exports
├── scripts/
│   ├── prepare_dataset.py        # Dataset splitting
│   ├── train.py                  # Training script
│   ├── evaluate.py               # Evaluation & visualization
│   └── export_coreml.py          # CoreML conversion
├── configs/
│   └── dataset.yaml              # Dataset configuration
├── TILE_DETECTION_PLAN.md        # Detailed implementation plan
├── LICENSE                       # MIT License
└── README.md                     # This file
```

## Requirements

### Hardware
- **Training:** Windows PC with NVIDIA GPU (RTX 3080 or similar recommended)
- **Deployment:** iOS device (iPhone/iPad)

### Software
- Python 3.10+ (3.11 recommended)
- CUDA 11.8 or 12.x
- cuDNN 8.x

## Installation

```bash
pip install -r requirements.txt
```

See [TILE_DETECTION_PLAN.md](TILE_DETECTION_PLAN.md) for detailed setup instructions.

## Quick Start

### 1. Collect Data
- Photograph 300-500 images of Carcassonne boards
- Include various game states (early, mid, late game)
- Vary lighting, angles, and surfaces
- Place photos in `data/raw/boards/`

### 2. Annotate Data
Install Label Studio:
```bash
pip install label-studio
label-studio start
```
- Create single-class "tile" annotations
- Export in YOLO format to `data/annotated/`

### 3. Prepare Dataset
```bash
python scripts/prepare_dataset.py
```

### 4. Train Model
```bash
python scripts/train.py
```

### 5. Evaluate
```bash
python scripts/evaluate.py
```

### 6. Export to CoreML
```bash
python scripts/export_coreml.py
```

## iOS Integration

The exported CoreML model (`CarcassonneTileDetector.mlpackage`) provides:

**Input:** RGB Image 640×640
**Output:** Bounding boxes + confidence scores for detected tiles

### Detection Output Structure

```swift
struct DetectedTile {
    let boundingBox: CGRect
    let confidence: Float
    let id: UUID
}
```

This output feeds directly into the classification pipeline for tile type identification.

## Workflow Pipeline

```
┌─────────────────┐      ┌─────────────────┐      ┌─────────────────┐
│   AR Pipeline   │      │ Tile Detection  │      │ Classification  │
│                 │      │                 │      │                 │
│ Perspective-    │─────▶│ YOLO Detection  │─────▶│  MobileNetV2    │
│ corrected image │      │ [DetectedTile]  │      │ Edge features   │
└─────────────────┘      └─────────────────┘      └─────────────────┘
```

## Documentation

For detailed information on each step, see [TILE_DETECTION_PLAN.md](TILE_DETECTION_PLAN.md), which includes:
- Photography guidelines
- Annotation best practices
- Training configuration details
- Troubleshooting guide
- Complete implementation checklist

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## Contributing

This is a personal project, but suggestions and improvements are welcome via issues.

## Acknowledgments

- Built with [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- Designed for integration with iOS CoreML framework
- Part of a larger Carcassonne AR assistance project
