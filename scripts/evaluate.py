"""
Compute gIoU and cIoU from A4-Agent's inference/agent.py output.

Expects the folder structure produced by agent.py:
    output/{dataset_name}/{model_name}/{sample_name}/mask.png       <- predicted mask
    output/{dataset_name}/{model_name}/{sample_name}/gt_mask.png    <- ground-truth mask

Usage:
    python evaluate_giou_ciou.py --output-dir output/3DOI/gpt-4o
"""

import argparse
import os
from pathlib import Path

import numpy as np
from PIL import Image


def load_binary_mask(path: str, threshold: int = 128) -> np.ndarray:
    """Load a mask image and binarize it (any non-black pixel counts as foreground)."""
    img = Image.open(path).convert("L")  # grayscale
    arr = np.array(img)
    return (arr >= threshold).astype(np.uint8)


def compute_iou(pred: np.ndarray, gt: np.ndarray) -> tuple[int, int]:
    """Return (intersection, union) pixel counts between two binary masks."""
    if pred.shape != gt.shape:
        # Resize prediction to match ground truth if needed
        pred_img = Image.fromarray(pred * 255).resize((gt.shape[1], gt.shape[0]), Image.NEAREST)
        pred = (np.array(pred_img) >= 128).astype(np.uint8)

    intersection = int(np.logical_and(pred, gt).sum())
    union = int(np.logical_or(pred, gt).sum())
    return intersection, union


def main():
    parser = argparse.ArgumentParser(description="Compute gIoU / cIoU from A4-Agent output folder")
    parser.add_argument(
        "--output-dir",
        type=str,
        required=True,
        help="Path to output/{dataset_name}/{model_name} folder containing per-sample subfolders",
    )
    parser.add_argument(
        "--threshold",
        type=int,
        default=128,
        help="Grayscale threshold above which a pixel counts as foreground (default: 128)",
    )
    args = parser.parse_args()

    root = Path(args.output_dir)
    if not root.exists():
        raise FileNotFoundError(f"Output directory not found: {root}")

    sample_dirs = sorted([d for d in root.iterdir() if d.is_dir()])

    per_sample_ious = []
    total_intersection = 0
    total_union = 0
    skipped = []

    for sample_dir in sample_dirs:
        pred_path = sample_dir / "mask.png"
        gt_path = sample_dir / "gt_mask.png"

        if not pred_path.exists() or not gt_path.exists():
            skipped.append(sample_dir.name)
            continue

        pred_mask = load_binary_mask(str(pred_path), args.threshold)
        gt_mask = load_binary_mask(str(gt_path), args.threshold)

        intersection, union = compute_iou(pred_mask, gt_mask)

        # Avoid division by zero when both masks are empty
        iou = intersection / union if union > 0 else 1.0
        per_sample_ious.append(iou)

        total_intersection += intersection
        total_union += union

    if not per_sample_ious:
        print("No valid sample pairs found (mask.png + gt_mask.png). Nothing to evaluate.")
        return

    gIoU = 100.0 * sum(per_sample_ious) / len(per_sample_ious)
    cIoU = 100.0 * total_intersection / total_union if total_union > 0 else 0.0

    print("=" * 50)
    print(f"Evaluated {len(per_sample_ious)} samples")
    if skipped:
        print(f"Skipped {len(skipped)} samples missing mask.png or gt_mask.png:")
        for name in skipped[:10]:
            print(f"  - {name}")
        if len(skipped) > 10:
            print(f"  ... and {len(skipped) - 10} more")
    print("-" * 50)
    print(f"gIoU: {gIoU:.2f}")
    print(f"cIoU: {cIoU:.2f}")
    print("=" * 50)


if __name__ == "__main__":
    main()