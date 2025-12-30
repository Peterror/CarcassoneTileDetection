"""
Prepare YOLO OBB dataset by splitting annotated data into train/val/test sets.

This script:
- Reads annotated images and labels from data/annotated/
- Validates that each image has a corresponding label file
- Validates OBB format (class_id + 4 x,y corner coordinates = 9 values)
- Splits data into train (70%), val (15%), test (15%)
- Copies files to data/dataset/ subdirectories
"""

import os
import shutil
import random
from pathlib import Path
from typing import List, Tuple

# Configuration
ANNOTATED_DIR = Path("data/annotated")
DATASET_DIR = Path("data/dataset")
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

# Supported image extensions
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.tif'}


def get_image_files(images_dir: Path) -> List[Path]:
    """Get all image files from the directory."""
    images = set()
    for ext in IMAGE_EXTENSIONS:
        images.update(images_dir.glob(f"*{ext}"))
        images.update(images_dir.glob(f"*{ext.upper()}"))
    # Use set to deduplicate (Windows is case-insensitive)
    return sorted(list(images))


def validate_dataset(images_dir: Path, labels_dir: Path) -> Tuple[List[Path], List[Path]]:
    """
    Validate that each image has a corresponding label file.

    Returns:
        Tuple of (valid_images, valid_labels)
    """
    images = get_image_files(images_dir)

    if not images:
        raise ValueError(f"No images found in {images_dir}")

    valid_images = []
    valid_labels = []
    missing_labels = []

    for img_path in images:
        label_path = labels_dir / f"{img_path.stem}.txt"
        if label_path.exists():
            valid_images.append(img_path)
            valid_labels.append(label_path)
        else:
            missing_labels.append(img_path.name)

    if missing_labels:
        print(f"⚠️  Warning: {len(missing_labels)} images missing label files:")
        for name in missing_labels[:10]:  # Show first 10
            print(f"   - {name}")
        if len(missing_labels) > 10:
            print(f"   ... and {len(missing_labels) - 10} more")
        print()

    print(f"✓ Found {len(valid_images)} valid image-label pairs")
    return valid_images, valid_labels


def split_dataset(images: List[Path], labels: List[Path]) -> dict:
    """
    Split dataset into train/val/test sets.

    Returns:
        Dictionary with 'train', 'val', 'test' keys containing (images, labels) tuples
    """
    # Shuffle with fixed seed for reproducibility
    combined = list(zip(images, labels))
    random.seed(RANDOM_SEED)
    random.shuffle(combined)

    total = len(combined)
    train_end = int(total * TRAIN_RATIO)
    val_end = train_end + int(total * VAL_RATIO)

    splits = {
        'train': combined[:train_end],
        'val': combined[train_end:val_end],
        'test': combined[val_end:]
    }

    print(f"\nDataset split:")
    print(f"  Train: {len(splits['train'])} images ({len(splits['train'])/total*100:.1f}%)")
    print(f"  Val:   {len(splits['val'])} images ({len(splits['val'])/total*100:.1f}%)")
    print(f"  Test:  {len(splits['test'])} images ({len(splits['test'])/total*100:.1f}%)")
    print()

    return splits


def link_files(splits: dict, dataset_dir: Path):
    """Create symlinks to files in their respective train/val/test directories."""
    for split_name, pairs in splits.items():
        img_dest = dataset_dir / split_name / "images"
        lbl_dest = dataset_dir / split_name / "labels"

        # Ensure directories exist
        img_dest.mkdir(parents=True, exist_ok=True)
        lbl_dest.mkdir(parents=True, exist_ok=True)

        print(f"Creating links for {split_name} set...")
        use_symlinks = True
        symlink_failed_warned = False

        for img_path, lbl_path in pairs:
            img_link = img_dest / img_path.name
            lbl_link = lbl_dest / lbl_path.name

            # Remove existing links/files if they exist
            if img_link.exists() or img_link.is_symlink():
                img_link.unlink()
            if lbl_link.exists() or lbl_link.is_symlink():
                lbl_link.unlink()

            # Create symlinks or copy (with fallback on Windows permission error)
            if use_symlinks:
                try:
                    img_link.symlink_to(img_path.resolve())
                    lbl_link.symlink_to(lbl_path.resolve())
                except OSError as e:
                    # WinError 1314: privilege not held for symlinks on Windows
                    if e.winerror == 1314 or "privilege" in str(e).lower():
                        if not symlink_failed_warned:
                            print(f"⚠️  Symlink creation requires admin privileges on Windows, copying instead...")
                            symlink_failed_warned = True
                        use_symlinks = False
                        # Copy this file since symlink failed
                        shutil.copy2(img_path, img_link)
                        shutil.copy2(lbl_path, lbl_link)
                    else:
                        raise
            else:
                # Symlinks failed earlier, just copy
                shutil.copy2(img_path, img_link)
                shutil.copy2(lbl_path, lbl_link)

        action = "Linked" if use_symlinks else "Copied"
        print(f"✓ {action} {len(pairs)} files to {split_name}/")

    print()


def verify_obb_labels(labels: List[Path]):
    """Verify that label files are in correct YOLO OBB format (9 values per line)."""
    issues = []
    total_annotations = 0

    for lbl_path in labels[:100]:  # Check first 100 labels
        try:
            with open(lbl_path, 'r') as f:
                lines = f.readlines()

            for line_num, line in enumerate(lines, 1):
                line = line.strip()
                if not line:
                    continue

                total_annotations += 1
                parts = line.split()

                # OBB format: class_id x1 y1 x2 y2 x3 y3 x4 y4 (9 values)
                if len(parts) != 9:
                    issues.append(f"{lbl_path.name}:{line_num} - Expected 9 values (OBB format), got {len(parts)}")
                    continue

                try:
                    class_id = int(parts[0])
                    coords = [float(x) for x in parts[1:9]]

                    # Verify class_id is 0 (single class: "tile")
                    if class_id != 0:
                        issues.append(f"{lbl_path.name}:{line_num} - Class ID should be 0, got {class_id}")

                    # Verify coordinates are normalized (0-1)
                    for i, coord in enumerate(coords):
                        if not 0 <= coord <= 1:
                            issues.append(f"{lbl_path.name}:{line_num} - Coordinate {i+1} out of range [0,1]: {coord:.4f}")
                            break

                except ValueError as e:
                    issues.append(f"{lbl_path.name}:{line_num} - Invalid number format: {e}")

        except Exception as e:
            issues.append(f"{lbl_path.name} - Error reading file: {e}")

    if issues:
        print("⚠️  Label format issues detected:")
        for issue in issues[:10]:
            print(f"   - {issue}")
        if len(issues) > 10:
            print(f"   ... and {len(issues) - 10} more")
        print()
        return False
    else:
        print(f"✓ Label format validation passed (checked {len(labels[:100])} files, {total_annotations} annotations)")
        print("  Format: class_id x1 y1 x2 y2 x3 y3 x4 y4 (OBB)")
        return True


def main():
    """Main execution function."""
    print("=" * 60)
    print("YOLO OBB Dataset Preparation Script")
    print("=" * 60)
    print()

    # Check if annotated directory exists
    images_dir = ANNOTATED_DIR / "images"
    labels_dir = ANNOTATED_DIR / "labels"

    if not images_dir.exists():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not labels_dir.exists():
        raise FileNotFoundError(f"Labels directory not found: {labels_dir}")

    # Validate dataset
    print("Step 1: Validating dataset...")
    images, labels = validate_dataset(images_dir, labels_dir)

    if len(images) < 50:
        print(f"⚠️  Warning: Only {len(images)} images found. Recommended minimum: 300")
        print()

    # Verify label format (OBB with 9 values)
    print("Step 2: Verifying OBB label format...")
    format_valid = verify_obb_labels(labels)
    print()

    if not format_valid:
        print("⚠️  Warning: Some labels have format issues. Review above errors before proceeding.")
        response = input("Continue anyway? (y/n): ")
        if response.lower() != 'y':
            print("Aborted.")
            return

    # Split dataset
    print("Step 3: Splitting dataset...")
    splits = split_dataset(images, labels)

    # Link files
    print("Step 4: Creating symlinks to dataset directory...")
    link_files(splits, DATASET_DIR)

    # Summary
    print("=" * 60)
    print("✓ Dataset preparation complete!")
    print("=" * 60)
    print()
    print("Next steps:")
    print("  1. Review the split in data/dataset/")
    print("  2. Update configs/dataset.yaml if needed")
    print("  3. Run: python scripts/train.py")
    print()
    print(f"Dataset location: {DATASET_DIR.absolute()}")


if __name__ == "__main__":
    main()
