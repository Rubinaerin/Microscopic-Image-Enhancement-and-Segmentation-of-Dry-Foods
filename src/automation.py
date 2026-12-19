"""Reusable batch-processing helpers for files, folders, and folder watchers."""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import cv2

from src.pipeline import FoodQualityPipeline
from src.reporting import export_metrics_csv

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def image_paths_in(directory: Path) -> list[Path]:
    """Return supported image files recursively, in deterministic order."""
    return sorted(
        path
        for path in directory.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def process_paths(
    paths: list[Path],
    output_dir: Path,
    *,
    invert_mask: bool = False,
    crop_borders: bool = True,
    enhance_method: str = "clahe",
    denoise_method: str = "bilateral",
    risk_threshold_pct: float = 5.0,
    append_summary: bool = False,
) -> tuple[list[dict[str, object]], Path]:
    """Process image paths and save final masks plus a metrics CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    mask_dir = output_dir / "masks"
    mask_dir.mkdir(exist_ok=True)
    pipeline = FoodQualityPipeline()
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows: list[dict[str, object]] = []

    for index, path in enumerate(paths, start=1):
        image = cv2.imread(str(path))
        if image is None:
            print(f"Skipped unreadable image: {path}")
            continue

        details = pipeline.run_with_details(
            image,
            invert_mask=invert_mask,
            crop_borders=crop_borders,
            enhance_method=enhance_method,
            denoise_method=denoise_method,
            risk_threshold_pct=risk_threshold_pct,
        )
        # Prefix prevents name collisions when a nested folder has duplicate names.
        mask_name = f"{index:03d}_{path.stem}_mask.png"
        mask_path = mask_dir / mask_name
        cv2.imwrite(str(mask_path), details["final_mask"])
        rows.append(
            {
                "timestamp": stamp,
                "source_file": path.name,
                "mask_file": str(mask_path),
                **details["metrics"],
            }
        )
        print(f"Processed: {path.name} -> {mask_path.name}")

    csv_path = output_dir / "batch_qc_summary.csv"
    if append_summary and csv_path.exists():
        with csv_path.open(newline="", encoding="utf-8-sig") as handle:
            existing_rows = list(csv.DictReader(handle))
        export_metrics_csv(existing_rows + rows, csv_path)
    else:
        export_metrics_csv(rows, csv_path)
    return rows, csv_path
