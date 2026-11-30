"""Compare enhancement methods against hand-drawn reference masks (IoU and Dice).

Usage (from the project root):
    python scripts/compare_methods.py --prepare   # export cropped images to annotate
    python scripts/compare_methods.py             # white mask = bright structures
    python scripts/compare_methods.py --invert    # white mask = dark structures

Reference masks: data/masks/<image name>.png, white (255) = foreground,
black (0) = background, same size as the image in data/annotation/.
"""
import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.pipeline import FoodQualityPipeline  # noqa: E402

RAW_DIR = ROOT / "data" / "raw" / "microscopy"
ANNOTATION_DIR = ROOT / "data" / "annotation"
MASK_DIR = ROOT / "data" / "masks"
RESULT_DIR = ROOT / "results"

pipeline = FoodQualityPipeline()


def no_equalization(gray):
    return gray


def histogram_equalization(gray):
    return pipeline.enhance_intensity(gray.astype(np.float32) / 255.0)


def clahe(gray):
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)


METHODS = {
    "none": no_equalization,
    "histeq": histogram_equalization,
    "clahe": clahe,
}


def segment(image_bgr, method, invert):
    """Run the project pipeline, swapping only the enhancement step."""
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    _, _, intensity = pipeline.rgb_to_hsi(image_rgb)
    gray = np.clip(intensity * 255, 0, 255).astype(np.uint8)
    otsu = pipeline.apply_otsu(METHODS[method](gray), invert=invert)
    return pipeline.apply_morphology(otsu)


def scores(predicted, reference):
    """Return (IoU, Dice) for two boolean masks."""
    overlap = np.logical_and(predicted, reference).sum()
    total = predicted.sum() + reference.sum()
    union = total - overlap
    if union == 0:
        return 1.0, 1.0
    return float(overlap / union), float(2 * overlap / total)


def load_cropped(path):
    image = cv2.imread(str(path))
    if image is None:
        raise SystemExit(f"Could not read image: {path}")
    return pipeline.crop_black_borders(image)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--prepare", action="store_true",
                        help="export cropped images for annotation and exit")
    parser.add_argument("--invert", action="store_true",
                        help="use when the reference foreground is the darker region")
    parser.add_argument("--pattern", default="*",
                        help='image name filter, e.g. "cornflakes*"')
    args = parser.parse_args()

    images = sorted(RAW_DIR.glob(f"{args.pattern}.png"))
    if not images:
        raise SystemExit(f"No matching PNG images in {RAW_DIR}")

    if args.prepare:
        ANNOTATION_DIR.mkdir(parents=True, exist_ok=True)
        for path in images:
            cv2.imwrite(str(ANNOTATION_DIR / path.name), load_cropped(path))
            print(f"Saved: data/annotation/{path.name}")
        return

    rows = []
    for path in images:
        mask_path = MASK_DIR / path.name
        if not mask_path.exists():
            print(f"Skipped (no reference mask): {path.name}")
            continue

        image = load_cropped(path)
        reference = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if reference is None:
            raise SystemExit(f"Could not read mask: {mask_path}")
        if reference.shape != image.shape[:2]:
            height, width = image.shape[:2]
            raise SystemExit(
                f"{path.name}: mask is {reference.shape[1]}x{reference.shape[0]}, "
                f"expected {width}x{height}"
            )
        if np.mean((reference > 10) & (reference < 245)) > 0.05:
            raise SystemExit(f"{path.name}: mask must be black and white only")

        for method in METHODS:
            iou, dice = scores(segment(image, method, args.invert) > 0,
                               reference > 127)
            rows.append({"image": path.name, "method": method,
                         "foreground": "dark" if args.invert else "bright",
                         "iou": round(iou, 4), "dice": round(dice, 4)})

    if not rows:
        raise SystemExit("No scores computed. Add reference masks to data/masks/.")

    RESULT_DIR.mkdir(exist_ok=True)
    suffix = "dark" if args.invert else "bright"
    if args.pattern != "*":
        suffix += "_" + "".join(c for c in args.pattern if c.isalnum() or c == "_")
    out_path = RESULT_DIR / f"scores_{suffix}.csv"
    with out_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'Image':32}{'Method':10}{'IoU':>8}{'Dice':>8}")
    for row in rows:
        print(f"{row['image']:32}{row['method']:10}{row['iou']:8.3f}{row['dice']:8.3f}")

    count = len(rows) // len(METHODS)
    print(f"\nMean over {count} image(s)")
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        iou = np.mean([row["iou"] for row in selected])
        dice = np.mean([row["dice"] for row in selected])
        print(f"{method:10} IoU {iou:.3f}  Dice {dice:.3f}")
    print(f"\nSaved: {out_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
