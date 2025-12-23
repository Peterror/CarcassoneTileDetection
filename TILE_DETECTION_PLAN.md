# Tile Detection Pipeline Plan (Phase 3)

## Overview

This document outlines the complete workflow for training a YOLOv8-nano tile detection model on Windows (RTX 3080) and deploying it to iOS via CoreML.

**Scope:** Tile localization only (single class "tile"). Classification is handled by a separate MobileNetV2 pipeline in Phase 4.

**Output Interface:** The detection pipeline outputs standardized `DetectedTile` structures that feed directly into the classification pipeline.

---

## 1. Environment Setup

### 1.1 Windows Training Environment

**Prerequisites:**
- Python 3.10+ (recommend 3.11)
- CUDA 11.8 or 12.x (match your driver version)
- cuDNN 8.x

**Installation:**
```bash
# Create virtual environment
python -m venv yolo_env
yolo_env\Scripts\activate

# Install PyTorch with CUDA support
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install Ultralytics
pip install ultralytics

# Install additional dependencies
pip install opencv-python pillow numpy matplotlib

# For CoreML export
pip install coremltools onnx onnxruntime
```

**Verify GPU:**
```python
import torch
print(torch.cuda.is_available())  # Should print True
print(torch.cuda.get_device_name(0))  # Should print "NVIDIA GeForce RTX 3080"
```

### 1.2 Project Directory Structure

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
│   ├── prepare_dataset.py       # Dataset splitting
│   ├── train.py                 # Training script
│   ├── evaluate.py              # Evaluation & visualization
│   └── export_coreml.py         # CoreML conversion
├── configs/
│   └── dataset.yaml             # Dataset configuration
└── README.md
```

---

## 2. Data Collection

### 2.1 Real Board Photography

**Target:** 300-500 photographs of real game boards

**Photography Guidelines:**

| Aspect | Recommendation |
|--------|----------------|
| Camera angle | 30-70° from horizontal (mimics real app usage) |
| Distance | Capture full board with ~10% margin |
| Resolution | Minimum 1920x1080, prefer higher |
| Focus | Ensure all tiles are sharp |
| Lighting | Vary between sessions (daylight, artificial, mixed) |

**Board Configurations to Capture:**

| Configuration | Target Photos | Notes |
|---------------|---------------|-------|
| Early game (5-15 tiles) | 60-80 | Sparse boards, clear tile separation |
| Mid game (20-40 tiles) | 100-150 | Typical game state |
| Late game (50-72+ tiles) | 100-150 | Dense boards, edge cases |
| River-only start | 40-60 | River placement phase |

**Surface Variation:**
- Wood table: ~40% of photos
- Wood floor: ~30% of photos
- White surface: ~30% of photos

**Photography Checklist per Session:**
- [ ] Vary camera position (different angles, distances)
- [ ] Include some photos with slight motion blur (realistic)
- [ ] Include photos with partial shadows
- [ ] Capture at different times of day if using natural light
- [ ] Mix tile arrangements (compact vs spread out)

### 2.2 Data Quality Considerations

**Good Photos:**
- All tiles clearly visible
- Consistent focus across the board
- Natural lighting variations

**Avoid:**
- Extreme angles (<20° from table)
- Heavy motion blur
- Tiles cut off at frame edges (>50% of tile outside frame)
- Strong reflections or glare washing out tiles

---

## 3. Data Annotation

### 3.1 Annotation Tool: Label Studio (Local)

**Why Label Studio:**
- Runs completely locally (no cloud upload)
- Easy installation and setup
- Native YOLO format export
- Good annotation UX for bounding boxes

**Installation:**
```bash
pip install label-studio

# Start Label Studio (runs on localhost:8080)
label-studio start
```

**Alternative: LabelImg (Simpler Desktop App)**

If you prefer a lightweight standalone app:
```bash
pip install labelImg
labelImg
```
LabelImg directly saves YOLO format annotations. Simpler but less features.

### 3.2 Label Studio Setup

1. **Create new project** with Object Detection template
2. **Configure labeling interface:**
```xml
<View>
  <Image name="image" value="$image"/>
  <RectangleLabels name="label" toName="image">
    <Label value="tile" background="green"/>
  </RectangleLabels>
</View>
```
3. **Import images** from `data/raw/boards/`
4. **Export format:** YOLO

### 3.3 Annotation Guidelines

**Class Configuration:**
- Single class: `tile` (class index: 0)

**Bounding Box Rules:**

| Rule | Description |
|------|-------------|
| Tight boxes | Box should tightly enclose the tile with minimal padding (~2-5px) |
| Full tiles only | Annotate complete tiles, skip tiles <50% visible at frame edges |
| Include shadows | Include the tile even if it has shadows on it |
| No duplicates | One box per tile |

**Visual Guide:**
```
✓ Good annotation:
┌─────────┐
│ ┌─────┐ │
│ │TILE │ │  <- Tight box around tile
│ └─────┘ │
└─────────┘

✗ Bad annotation:
┌───────────────┐
│               │
│    ┌─────┐    │  <- Too much padding
│    │TILE │    │
│    └─────┘    │
│               │
└───────────────┘
```

### 3.4 YOLO Annotation Format

Each image `image_001.jpg` has a corresponding `image_001.txt`:

```
# format: class_id center_x center_y width height (normalized 0-1)
0 0.234 0.567 0.089 0.091
0 0.323 0.567 0.088 0.090
0 0.412 0.567 0.087 0.089
```

**Coordinate System:**
- Origin: top-left of image
- Values normalized by image dimensions
- `center_x = (box_left + box_width/2) / image_width`
- `center_y = (box_top + box_height/2) / image_height`

### 3.5 Annotation Workflow

1. **Import images** into Label Studio project
2. **Annotate in batches** (50-100 images per session to avoid fatigue)
3. **Export** in YOLO format after each batch
4. **Verify** random samples after export

**Time Estimate:** ~20-40 seconds per image (depends on tile count)
- 500 images × 30 sec = ~4-5 hours total annotation time

---

## 4. Dataset Preparation

### 4.1 Dataset Configuration

Create `configs/dataset.yaml`:

```yaml
# Dataset configuration for YOLOv8
path: ../data/dataset  # Dataset root directory
train: train/images    # Train images (relative to path)
val: val/images        # Validation images (relative to path)
test: test/images      # Test images (relative to path)

# Class configuration
names:
  0: tile

# Number of classes
nc: 1
```

### 4.2 Dataset Splitting

**Split Ratios:**
- Train: 70%
- Validation: 15%
- Test: 15%

**Splitting Script:**
```python
# scripts/prepare_dataset.py

import os
import shutil
import random
from pathlib import Path

def split_dataset(source_dir, output_dir, train_ratio=0.7, val_ratio=0.15):
    """
    Split annotated images into train/val/test sets.
    Maintains image-label pairs together.
    """
    images_dir = Path(source_dir) / "images"
    labels_dir = Path(source_dir) / "labels"

    # Get all image files
    image_files = list(images_dir.glob("*.jpg")) + list(images_dir.glob("*.png"))
    random.shuffle(image_files)

    # Calculate split indices
    n = len(image_files)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))

    splits = {
        "train": image_files[:train_end],
        "val": image_files[train_end:val_end],
        "test": image_files[val_end:]
    }

    # Copy files to split directories
    for split_name, files in splits.items():
        split_images = Path(output_dir) / split_name / "images"
        split_labels = Path(output_dir) / split_name / "labels"
        split_images.mkdir(parents=True, exist_ok=True)
        split_labels.mkdir(parents=True, exist_ok=True)

        for img_path in files:
            # Copy image
            shutil.copy(img_path, split_images / img_path.name)

            # Copy corresponding label
            label_name = img_path.stem + ".txt"
            label_path = labels_dir / label_name
            if label_path.exists():
                shutil.copy(label_path, split_labels / label_name)

    print(f"Dataset split complete:")
    print(f"  Train: {len(splits['train'])} images")
    print(f"  Val: {len(splits['val'])} images")
    print(f"  Test: {len(splits['test'])} images")

if __name__ == "__main__":
    split_dataset(
        source_dir="data/annotated",
        output_dir="data/dataset"
    )
```

### 4.3 Data Augmentation

YOLOv8 includes built-in augmentation applied automatically during training. Default settings work well, but can be customized:

```python
# Augmentation settings (applied during training)
AUGMENTATION_CONFIG = {
    "hsv_h": 0.015,        # Hue augmentation
    "hsv_s": 0.4,          # Saturation augmentation
    "hsv_v": 0.3,          # Value/brightness augmentation
    "degrees": 5.0,        # Rotation (+/- degrees)
    "translate": 0.1,      # Translation (+/- fraction)
    "scale": 0.2,          # Scale (+/- gain)
    "flipud": 0.0,         # Vertical flip (disabled)
    "fliplr": 0.5,         # Horizontal flip
    "mosaic": 0.5,         # Mosaic augmentation
    "mixup": 0.1,          # MixUp augmentation
}
```

---

## 5. Model Training

### 5.1 Training Script

```python
# scripts/train.py

from ultralytics import YOLO

def train_model():
    # Load pretrained YOLOv8-nano
    model = YOLO("yolov8n.pt")

    # Train the model
    results = model.train(
        data="configs/dataset.yaml",
        epochs=100,
        imgsz=640,
        batch=16,                    # RTX 3080 handles this well
        device=0,                    # GPU device
        workers=8,                   # Data loading workers
        patience=20,                 # Early stopping patience
        save=True,
        save_period=10,              # Save every 10 epochs
        project="models/weights",
        name="carcassonne_tile_detector",

        # Augmentation
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.3,
        degrees=5.0,
        translate=0.1,
        scale=0.2,
        flipud=0.0,
        fliplr=0.5,
        mosaic=0.5,
        mixup=0.1,

        # Optimization
        optimizer="AdamW",
        lr0=0.001,
        lrf=0.01,
        warmup_epochs=3,
        weight_decay=0.0005,

        # Loss weights
        box=7.5,
        cls=0.5,
        dfl=1.5,
    )

    return results

if __name__ == "__main__":
    train_model()
```

### 5.2 Training Metrics

**Target Metrics:**

| Metric | Target | Acceptable |
|--------|--------|------------|
| mAP50 | >0.90 | >0.85 |
| mAP50-95 | >0.70 | >0.60 |
| Precision | >0.90 | >0.85 |
| Recall | >0.90 | >0.85 |

**Monitor with TensorBoard:**
```bash
tensorboard --logdir models/weights/carcassonne_tile_detector
```

### 5.3 Expected Training Time

| Configuration | Estimated Time |
|---------------|----------------|
| 400 images, 100 epochs, batch=16 | ~2-3 hours |
| 400 images, 100 epochs, batch=8 | ~3-4 hours |

### 5.4 Training Tips

1. **Start with a validation run** (30 epochs) to verify pipeline works
2. **Monitor validation loss** - if it increases while train decreases → overfitting
3. **Check predictions visually** at epochs 10, 30, 50
4. **If mAP plateaus below target:**
   - Add more training data
   - Increase augmentation strength slightly
   - Try yolov8s.pt (small) if data supports it

---

## 6. Model Evaluation

### 6.1 Evaluation Script

```python
# scripts/evaluate.py

from ultralytics import YOLO
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

def evaluate_model(model_path):
    """Run quantitative evaluation on test set."""
    model = YOLO(model_path)

    metrics = model.val(
        data="configs/dataset.yaml",
        split="test",
        imgsz=640,
        batch=16,
        conf=0.25,
        iou=0.6,
        device=0,
    )

    print("\n=== Evaluation Results ===")
    print(f"mAP50:     {metrics.box.map50:.4f}")
    print(f"mAP50-95:  {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.p[0]:.4f}")
    print(f"Recall:    {metrics.box.r[0]:.4f}")

    return metrics


def visualize_predictions(model_path, image_dir, num_samples=10, output_dir="evaluation_results"):
    """Visualize model predictions on test images."""
    model = YOLO(model_path)
    output_path = Path(output_dir)
    output_path.mkdir(exist_ok=True)

    image_files = list(Path(image_dir).glob("*.jpg")) + list(Path(image_dir).glob("*.png"))
    samples = image_files[:num_samples]

    for img_path in samples:
        results = model(str(img_path), conf=0.25, iou=0.6)
        annotated = results[0].plot()

        output_file = output_path / f"pred_{img_path.name}"
        cv2.imwrite(str(output_file), annotated)

        num_detections = len(results[0].boxes)
        print(f"{img_path.name}: {num_detections} tiles detected")

    print(f"\nVisualizations saved to {output_dir}/")


def create_evaluation_grid(model_path, image_dir, output_file="evaluation_grid.png"):
    """Create a 3x3 grid of predictions for quick review."""
    model = YOLO(model_path)
    image_files = list(Path(image_dir).glob("*.jpg"))[:9]

    fig, axes = plt.subplots(3, 3, figsize=(15, 15))
    axes = axes.flatten()

    for ax, img_path in zip(axes, image_files):
        results = model(str(img_path), conf=0.25)
        annotated = results[0].plot()
        annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

        ax.imshow(annotated_rgb)
        ax.set_title(f"{len(results[0].boxes)} tiles")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    plt.close()
    print(f"Evaluation grid saved to {output_file}")


if __name__ == "__main__":
    model_path = "models/weights/carcassonne_tile_detector/weights/best.pt"
    test_images = "data/dataset/test/images"

    evaluate_model(model_path)
    visualize_predictions(model_path, test_images)
    create_evaluation_grid(model_path, test_images)
```

### 6.2 Failure Analysis

After evaluation, manually review predictions looking for:

| Issue | Indicates | Action |
|-------|-----------|--------|
| False positives (non-tiles detected) | Background confusion | Add more background variety to training |
| False negatives (missed tiles) | Insufficient examples | Add more photos of that tile type/condition |
| Poor localization | Annotation quality | Review and correct annotations |

---

## 7. CoreML Export

### 7.1 Export Script

```python
# scripts/export_coreml.py

from ultralytics import YOLO
from pathlib import Path
import shutil

def export_to_coreml(model_path, output_dir="models/export"):
    """Export trained model to CoreML format."""
    model = YOLO(model_path)

    # Export to CoreML
    model.export(
        format="coreml",
        imgsz=640,
        half=True,               # FP16 for smaller size
        nms=True,                # Include NMS in model
    )

    # Move to export directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    source = Path(model_path).with_suffix(".mlpackage")
    if source.exists():
        dest = output_path / "CarcassonneTileDetector.mlpackage"
        if dest.exists():
            shutil.rmtree(dest)
        shutil.move(str(source), str(dest))
        print(f"CoreML model saved to: {dest}")

if __name__ == "__main__":
    model_path = "models/weights/carcassonne_tile_detector/weights/best.pt"
    export_to_coreml(model_path)
```

### 7.2 Expected Model Specifications

**CoreML Model Interface:**

| Property | Value |
|----------|-------|
| Input | RGB Image 640×640 |
| Output | Bounding boxes + confidence scores |
| Format | .mlpackage |
| Size target | <10MB (FP16) |

---

## 8. iOS Integration Interface

### 8.1 Detection Output Protocol

To ensure seamless integration with the classification pipeline (Phase 4):

```swift
/// Output from YOLO tile detection
struct DetectedTile {
    /// Bounding box in image coordinates (pixels)
    let boundingBox: CGRect

    /// Detection confidence (0.0 - 1.0)
    let confidence: Float

    /// Unique identifier for tracking
    let id: UUID
}

/// Protocol for tile detection
protocol TileDetectorProtocol {
    /// Detect tiles in a top-down board image
    /// - Parameter image: Perspective-corrected board image from AR pipeline
    /// - Returns: Array of detected tiles
    func detectTiles(in image: UIImage) async throws -> [DetectedTile]
}
```

### 8.2 Classification Pipeline Input

The classification pipeline (Phase 4) expects:

```swift
/// Input for classification pipeline
struct TileForClassification {
    /// Cropped tile image (64×64, extracted from DetectedTile.boundingBox)
    let image: UIImage

    /// Original detection (for result correlation)
    let detection: DetectedTile

    /// Grid position (calculated from bounding box)
    let gridPosition: GridPosition
}
```

### 8.3 Integration Points

```
AR Pipeline (Phase 2)          Detection (Phase 3)         Classification (Phase 4)
┌─────────────────────┐       ┌─────────────────────┐     ┌─────────────────────┐
│ Perspective-        │       │ YOLO Detection      │     │ MobileNetV2         │
│ corrected image     │──────▶│ [DetectedTile]      │────▶│ Edge classification │
│ (UIImage)           │       │                     │     │ Features            │
└─────────────────────┘       └─────────────────────┘     └─────────────────────┘
```

---

## 9. Checklist & Milestones

### Phase 3a: Environment Setup
- [ ] Install Python 3.11 and create virtual environment
- [ ] Install PyTorch with CUDA support
- [ ] Install Ultralytics and dependencies
- [ ] Verify GPU acceleration (`torch.cuda.is_available()`)
- [ ] Create project directory structure

### Phase 3b: Data Collection
- [ ] Photograph 100+ early/mid game boards
- [ ] Photograph 100+ late game boards
- [ ] Photograph 50+ river configurations
- [ ] Vary surfaces (wood table, floor, white)
- [ ] Vary lighting conditions
- [ ] **Total: 300-500 images**

### Phase 3c: Annotation
- [ ] Install Label Studio locally
- [ ] Configure project for single-class detection
- [ ] Annotate all images (~4-6 hours)
- [ ] Quality check: review 10% of annotations
- [ ] Export in YOLO format

### Phase 3d: Dataset Preparation
- [ ] Run dataset splitting script (70/15/15)
- [ ] Verify train/val/test structure
- [ ] Create dataset.yaml configuration

### Phase 3e: Training
- [ ] Run validation training (30 epochs)
- [ ] Verify metrics improving
- [ ] Run full training (100 epochs)
- [ ] **Achieve: mAP50 > 0.85**

### Phase 3f: Evaluation
- [ ] Run quantitative evaluation on test set
- [ ] Generate prediction visualizations
- [ ] Review failure cases
- [ ] Iterate if needed

### Phase 3g: Export
- [ ] Export to CoreML format
- [ ] Verify model size <10MB
- [ ] Test model loads (on macOS if available)

### Phase 3h: Integration Ready
- [ ] Model file ready for Xcode import
- [ ] Detection protocol defined
- [ ] Documentation for Phase 4 handoff complete

---

## 10. Troubleshooting

### Training Issues

| Issue | Cause | Solution |
|-------|-------|----------|
| CUDA out of memory | Batch too large | Reduce batch to 8 |
| Loss not decreasing | LR too high/low | Try lr0=0.01 or 0.0001 |
| mAP stuck ~0.5 | Insufficient data | Add more training images |
| High train, low val mAP | Overfitting | Increase augmentation |

### CoreML Export Issues

| Issue | Solution |
|-------|----------|
| Export fails | `pip install -U coremltools` |
| Model too large | Use `half=True` |
| Missing NMS | Add `nms=True` to export |

### Annotation Issues

| Issue | Solution |
|-------|----------|
| Boxes offset in training | Verify YOLO format (normalized, center-based) |
| Missing labels | Ensure .txt file exists for every .jpg |
| Class mismatch | Verify class index is 0 |

---

## Appendix A: Optional - Synthetic Data Generation

If real photography proves insufficient, synthetic board generation can supplement training data. This involves:
1. Using individual tile photos (from classification dataset)
2. Programmatically compositing them into board configurations
3. Adding background textures and augmentations

**When to consider:**
- Real photos < 200 images
- Model mAP stuck below 0.80
- Specific board configurations underrepresented

**Implementation:** Create a Python script that:
- Loads individual tile images
- Generates connected tile positions (simulating game growth)
- Composites tiles onto background textures
- Applies lighting/noise augmentation
- Outputs YOLO-format annotations

This is a significant feature that can be developed separately if needed.

---

## Appendix B: Licensing Notes

**Ultralytics AGPL-3.0 License:**
- Training code (runs on Windows PC) uses Ultralytics
- Trained model weights are NOT covered by AGPL (they are output data)
- iOS app uses CoreML (Apple's framework) - no Ultralytics code
- **Result:** Your iOS app and CoreML model are free from AGPL obligations

This is the standard pattern for commercial ML deployment.

---

*Document Version: 1.0*
*Created: December 2025*
*Status: Ready for Implementation*
