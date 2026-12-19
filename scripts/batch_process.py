"""Process a folder or ZIP archive of images with the QC pipeline.

Examples:
    python scripts/batch_process.py --input data/raw/microscopy
    python scripts/batch_process.py --input incoming_images.zip --output results/batch_run
"""

from __future__ import annotations

import argparse
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.automation import image_paths_in, process_paths


def extract_zip_safely(archive_path: Path, destination: Path) -> None:
    """Extract a ZIP archive while rejecting members that escape destination."""
    destination_resolved = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination_resolved):
                raise ValueError(f"Unsafe ZIP member: {member.filename}")
        archive.extractall(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Image folder or ZIP archive")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "batch_run")
    parser.add_argument("--invert", action="store_true", help="Treat dark regions as foreground")
    parser.add_argument("--no-crop", action="store_true", help="Keep black screenshot borders")
    parser.add_argument("--enhance", choices=["none", "histeq", "clahe"], default="clahe")
    parser.add_argument("--denoise", choices=["none", "gaussian", "median", "bilateral"], default="bilateral")
    parser.add_argument("--risk-threshold", type=float, default=5.0)
    args = parser.parse_args()

    source = args.input.expanduser().resolve()
    if not source.exists():
        raise SystemExit(f"Input does not exist: {source}")

    temporary_dir: Path | None = None
    try:
        if source.suffix.lower() == ".zip":
            temporary_dir = Path(tempfile.mkdtemp(prefix="dry_food_batch_"))
            extract_zip_safely(source, temporary_dir)
            paths = image_paths_in(temporary_dir)
        elif source.is_dir():
            paths = image_paths_in(source)
        else:
            paths = [source] if source.suffix.lower() in {".jpg", ".jpeg", ".png"} else []

        if not paths:
            raise SystemExit("No supported JPG or PNG images found.")

        rows, csv_path = process_paths(
            paths,
            args.output.expanduser().resolve(),
            invert_mask=args.invert,
            crop_borders=not args.no_crop,
            enhance_method=args.enhance,
            denoise_method=args.denoise,
            risk_threshold_pct=args.risk_threshold,
        )
        print(f"Completed {len(rows)} image(s). Summary: {csv_path}")
    finally:
        if temporary_dir is not None:
            shutil.rmtree(temporary_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
