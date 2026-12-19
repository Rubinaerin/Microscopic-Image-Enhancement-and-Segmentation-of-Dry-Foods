"""Run the QC pipeline on a live USB camera or microscope stream.

Press S to save a snapshot and Q or Esc to exit.
"""

from __future__ import annotations

import argparse
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import FoodQualityPipeline


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--snapshot-dir", type=Path, default=ROOT / "data" / "snapshots")
    parser.add_argument("--invert", action="store_true")
    parser.add_argument("--no-crop", action="store_true")
    args = parser.parse_args()

    capture = cv2.VideoCapture(args.camera)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    if not capture.isOpened():
        raise SystemExit(f"Could not open camera index {args.camera}.")

    args.snapshot_dir.mkdir(parents=True, exist_ok=True)
    pipeline = FoodQualityPipeline()
    last_time = time.perf_counter()

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                print("Camera frame could not be read.")
                break

            details = pipeline.run_with_details(
                frame,
                invert_mask=args.invert,
                crop_borders=not args.no_crop,
                enhance_method="clahe",
                denoise_method="bilateral",
            )
            now = time.perf_counter()
            fps = 1.0 / max(now - last_time, 1e-6)
            last_time = now
            preview = cv2.cvtColor(details["original_rgb"], cv2.COLOR_RGB2BGR)
            metrics = details["metrics"]
            label = (
                f"FPS: {fps:.1f} | {metrics['qc_status']} | "
                f"Mask: {metrics['anomaly_ratio_pct']}%"
            )
            cv2.putText(preview, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
            cv2.imshow("Dry Food Live QC (S: snapshot, Q: quit)", preview)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                image_path = args.snapshot_dir / f"snapshot_{stamp}.png"
                mask_path = args.snapshot_dir / f"snapshot_{stamp}_mask.png"
                processed_bgr = cv2.cvtColor(details["original_rgb"], cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(image_path), processed_bgr)
                cv2.imwrite(str(mask_path), details["final_mask"])
                print(f"Saved snapshot: {image_path}")
    finally:
        capture.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
