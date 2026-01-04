"""
Train YOLOv8-nano OBB (Oriented Bounding Box) model for Carcassonne tile detection.

This script:
- Loads YOLOv8n-obb pretrained model
- Trains on the prepared dataset (data/dataset/)
- Uses configuration from configs/dataset.yaml
- Saves checkpoints to runs/obb/train/
"""

import os
import sys
from pathlib import Path
from ultralytics import YOLO

# Training configuration
CONFIG_PATH = Path("configs/dataset.yaml")
MODEL_NAME = "yolov8n-obb.pt"  # Pretrained YOLOv8-nano OBB model
EPOCHS = 100
BATCH_SIZE = 16
IMAGE_SIZE = 640
DEVICE = 0  # 0 for GPU, 'cpu' for CPU

# Early stopping
PATIENCE = 20  # Stop if no improvement for 20 epochs

# Augmentation settings
AUG_CONFIG = {
    'hsv_h': 0.015,      # HSV-Hue augmentation
    'hsv_s': 0.7,        # HSV-Saturation augmentation
    'hsv_v': 0.4,        # HSV-Value augmentation
    'degrees': 10.0,     # Rotation augmentation (+/- degrees)
    'translate': 0.1,    # Translation augmentation (+/- fraction)
    'scale': 0.5,        # Scaling augmentation (+/- gain)
    'flipud': 0.0,       # Vertical flip probability
    'fliplr': 0.5,       # Horizontal flip probability
    'mosaic': 1.0,       # Mosaic augmentation probability
    'mixup': 0.1,        # MixUp augmentation probability
}

# Optimizer settings
OPTIMIZER = 'AdamW'      # AdamW optimizer
LR0 = 0.01              # Initial learning rate
LRF = 0.01              # Final learning rate (lr0 * lrf)
MOMENTUM = 0.937        # SGD momentum/Adam beta1
WEIGHT_DECAY = 0.0005   # Optimizer weight decay


def check_environment():
    """Check if environment is properly configured."""
    print("=" * 60)
    print("Environment Check")
    print("=" * 60)

    # Check CUDA availability
    import torch
    cuda_available = torch.cuda.is_available()
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {cuda_available}")

    if cuda_available:
        print(f"CUDA version: {torch.version.cuda}")
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    else:
        print("⚠️  Training will use CPU (slower)")

    # Check dataset config
    if not CONFIG_PATH.exists():
        raise FileNotFoundError(f"Dataset config not found: {CONFIG_PATH}")

    print(f"✓ Dataset config: {CONFIG_PATH}")
    print()


def train_model():
    """Train the YOLOv8-nano OBB model."""
    print("=" * 60)
    print("YOLOv8-nano OBB Training")
    print("=" * 60)
    print()

    # Load pretrained model
    print(f"Loading model: {MODEL_NAME}")
    model = YOLO(MODEL_NAME)
    print("✓ Model loaded")
    print()

    # Training parameters
    print("Training Configuration:")
    print(f"  Epochs: {EPOCHS}")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Image size: {IMAGE_SIZE}")
    print(f"  Device: {'GPU' if DEVICE == 0 else 'CPU'}")
    print(f"  Optimizer: {OPTIMIZER}")
    print(f"  Learning rate: {LR0} → {LR0 * LRF}")
    print(f"  Early stopping patience: {PATIENCE}")
    print()

    # Start training
    print("Starting training...")
    print("-" * 60)

    results = model.train(
        data=str(CONFIG_PATH),
        epochs=EPOCHS,
        batch=BATCH_SIZE,
        imgsz=IMAGE_SIZE,
        device=DEVICE,

        # Early stopping
        patience=PATIENCE,

        # Augmentation
        **AUG_CONFIG,

        # Optimizer
        optimizer=OPTIMIZER,
        lr0=LR0,
        lrf=LRF,
        momentum=MOMENTUM,
        weight_decay=WEIGHT_DECAY,

        # Checkpoints
        save=True,
        save_period=10,  # Save checkpoint every 10 epochs

        # Validation
        val=True,

        # Logging
        plots=True,
        verbose=True,

        # Project organization
        project='runs/obb',
        name='train',
        exist_ok=False,  # Create new folder for each run
    )

    print()
    print("-" * 60)
    print("✓ Training complete!")
    print()

    return results


def print_results(results):
    """Print training results summary."""
    print("=" * 60)
    print("Training Results Summary")
    print("=" * 60)

    # Get the best model path
    best_model = Path(results.save_dir) / 'weights' / 'best.pt'
    last_model = Path(results.save_dir) / 'weights' / 'last.pt'

    print(f"Best model: {best_model}")
    print(f"Last model: {last_model}")
    print()

    # Results location
    print(f"Results directory: {results.save_dir}")
    print("  - weights/best.pt    (best checkpoint)")
    print("  - weights/last.pt    (last checkpoint)")
    print("  - results.png        (training curves)")
    print("  - confusion_matrix.png")
    print("  - val_batch*.jpg     (validation predictions)")
    print()

    print("Next steps:")
    print("  1. Review training curves in results.png")
    print("  2. Check validation predictions in val_batch*.jpg")
    print("  3. Run: python scripts/evaluate.py")
    print("  4. Export to CoreML: python scripts/export_coreml.py")
    print()


def main():
    """Main execution function."""
    try:
        # Check environment
        check_environment()

        # Train model
        results = train_model()

        # Print results
        print_results(results)

    except KeyboardInterrupt:
        print("\n\n⚠️  Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        print(f"\n\n❌ Error during training: {e}")
        raise


if __name__ == "__main__":
    main()
