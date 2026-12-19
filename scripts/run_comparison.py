from datetime import datetime
from pathlib import Path
import sys
import cv2
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.pipeline import FoodQualityPipeline
from src.reporting import export_metrics_csv, export_qc_pdf

RAW_DIR = PROJECT_ROOT / "data" / "raw"
MICROSCOPY_DIR = RAW_DIR / "microscopy"
OUT_DIR = PROJECT_ROOT / "data" / "processed"
RESULT_DIR = PROJECT_ROOT / "results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

pipeline = FoodQualityPipeline()
SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png")
image_paths = [
    path
    for path in sorted(RAW_DIR.rglob("*"))
    if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
]

summary_rows = []
sample_pdf_payload = None

if not image_paths:
    print(f"Warning: no images were found in {RAW_DIR}.")
else:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    for path in image_paths:
        img = cv2.imread(str(path))
        if img is None:
            continue

        source_type = "microscopy" if MICROSCOPY_DIR in path.parents else "macro"
        details = pipeline.run_with_details(
            img,
            enhance_method="clahe",
            denoise_method="bilateral",
            invert_mask=False,
            min_area=25,
        )
        metrics = dict(details["metrics"])

        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        axes[0].imshow(details["original_rgb"])
        axes[0].set_title("Original (RGB)")
        axes[0].axis("off")

        axes[1].imshow(details["enhanced"], cmap="gray")
        axes[1].set_title("Enhanced (HSI-I + CLAHE)")
        axes[1].axis("off")

        axes[2].imshow(details["final_mask"], cmap="gray")
        axes[2].set_title(
            f"Mask ({metrics['qc_status']} / {metrics['anomaly_ratio_pct']}%)"
        )
        axes[2].axis("off")

        out_path = OUT_DIR / f"compare_{path.stem}.png"
        plt.tight_layout()
        plt.savefig(out_path, dpi=150)
        plt.close()
        print(f"Saved: {out_path}")

        summary_rows.append(
            {
                "timestamp": stamp,
                "image": path.name,
                "source_type": source_type,
                **metrics,
            }
        )

        if path.name == "cornflakes_100x_a.png":
            sample_pdf_payload = (path.name, details)

    if summary_rows:
        csv_path = export_metrics_csv(summary_rows, RESULT_DIR / "qc_summary.csv")
        print(f"Saved summary: {csv_path}")

    if sample_pdf_payload is not None:
        name, details = sample_pdf_payload
        pdf_path = export_qc_pdf(
            name,
            details["original_rgb"],
            details["enhanced"],
            details["final_mask"],
            details["metrics"],
            details["regions"],
            RESULT_DIR / "sample_qc_report.pdf",
            method_label=f"HSI-I + CLAHE + Bilateral + Otsu ({stamp})",
        )
        print(f"Saved PDF: {pdf_path}")