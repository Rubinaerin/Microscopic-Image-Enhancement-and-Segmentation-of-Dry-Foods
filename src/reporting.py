import csv
from datetime import datetime
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


def export_metrics_csv(rows: list[dict[str, object]], output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return output_path
    fieldnames = list(rows[0].keys())
    with output_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return output_path


def export_qc_pdf(
    image_name: str,
    original_rgb: np.ndarray,
    enhanced: np.ndarray,
    final_mask: np.ndarray,
    metrics: dict[str, object],
    regions: list[dict[str, object]],
    output_path: Path,
    method_label: str = "HSI-I + CLAHE + Bilateral + Otsu",
) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with PdfPages(output_path) as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.suptitle(f"QC Report — {image_name}", fontsize=14, fontweight="bold")

        axes = [fig.add_subplot(2, 3, i + 1) for i in range(3)]
        axes[0].imshow(original_rgb)
        axes[0].set_title("Original (RGB)")
        axes[0].axis("off")

        axes[1].imshow(enhanced, cmap="gray")
        axes[1].set_title("Enhanced (CLAHE)")
        axes[1].axis("off")

        axes[2].imshow(final_mask, cmap="gray")
        axes[2].set_title("Segmented Mask (Un-calibrated)")
        axes[2].axis("off")

        top_cats = ", ".join(sorted({str(r["category"]) for r in regions[:5]})) or "None"
        summary_lines = [
            f"Timestamp:        {timestamp}",
            f"Method:           {method_label}",
            f"Status (raw):     {metrics.get('qc_status')}",
            f"Mask Area Ratio:  {metrics.get('anomaly_ratio_pct')}%",
            f"Threshold:        {metrics.get('risk_threshold_pct')}%",
            f"Contour Count:    {metrics.get('contour_count')}",
            f"Largest Area:     {metrics.get('largest_contour_pct')}%",
            f"Heuristic Cats:   {top_cats}",
            "Note:             Rule-based categories; mask requires reference-based calibration.",
        ]
        ax_text = fig.add_subplot(2, 1, 2)
        ax_text.axis("off")
        ax_text.text(
            0.02,
            0.92,
            "\n".join(summary_lines),
            va="top",
            fontsize=10.5,
            family="monospace",
        )

        plt.tight_layout(rect=[0, 0, 1, 0.95])
        pdf.savefig(fig)
        plt.close(fig)

    return output_path