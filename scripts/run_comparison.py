import os
import sys
from pathlib import Path
import cv2
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.pipeline import FoodQualityPipeline

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(exist_ok=True)

pipeline = FoodQualityPipeline()
SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png")
image_paths = [
    path
    for path in sorted(RAW_DIR.rglob("*"))
    if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
]

if not image_paths:
    print(f"Warning: no images were found in {RAW_DIR}.")
else:
    for path in image_paths:
        img = cv2.imread(str(path))
        if img is None:
            continue

        results = pipeline.run(img)
        filename = path.name

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(results["original_rgb"])
        axes[0].set_title("Original (RGB)")
        axes[0].axis("off")

        axes[1].imshow(results["enhanced"], cmap="gray")
        axes[1].set_title("Enhanced (HSI-I + HistEq)")
        axes[1].axis("off")

        axes[2].imshow(results["final_mask"], cmap="gray")
        axes[2].set_title("Binary Mask (Otsu + Morphology)")
        axes[2].axis("off")

        stem = path.stem
        out_path = OUT_DIR / f"compare_{stem}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Saved: {out_path}")
