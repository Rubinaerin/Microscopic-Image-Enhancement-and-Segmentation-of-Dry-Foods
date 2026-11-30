import os
import sys
import cv2
import matplotlib.pyplot as plt

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.pipeline import FoodQualityPipeline

RAW_DIR = "data/raw"
OUT_DIR = "data/processed"
os.makedirs(OUT_DIR, exist_ok=True)

pipeline = FoodQualityPipeline()
SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png")
image_paths = [
    os.path.join(RAW_DIR, filename)
    for filename in sorted(os.listdir(RAW_DIR))
    if filename.lower().endswith(SUPPORTED_EXTENSIONS)
]

if not image_paths:
    print(f"Warning: no images were found in {RAW_DIR}.")
else:
    for path in image_paths:
        img = cv2.imread(path)
        if img is None:
            continue

        results = pipeline.run(img)
        filename = os.path.basename(path)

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

        stem, _ = os.path.splitext(filename)
        out_path = os.path.join(OUT_DIR, f"compare_{stem}.png")
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Saved: {out_path}")
