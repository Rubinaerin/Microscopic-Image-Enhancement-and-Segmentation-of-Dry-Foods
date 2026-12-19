"""Watch a folder and process newly added JPG or PNG images.

Example:
    python scripts/watch_folder.py --watch-dir incoming --output results/watched
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.automation import SUPPORTED_EXTENSIONS, process_paths


def main() -> None:
    try:
        from watchdog.events import FileSystemEventHandler
        from watchdog.observers import Observer
    except ImportError as error:
        raise SystemExit("watchdog is required. Run: pip install -r requirements.txt") from error

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch-dir", type=Path, default=ROOT / "incoming")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "watched")
    parser.add_argument("--invert", action="store_true")
    parser.add_argument("--no-crop", action="store_true")
    args = parser.parse_args()

    watch_dir = args.watch_dir.expanduser().resolve()
    watch_dir.mkdir(parents=True, exist_ok=True)
    output_dir = args.output.expanduser().resolve()

    class ImageHandler(FileSystemEventHandler):
        processed_versions: dict[Path, int] = {}

        def _process(self, candidate: str) -> None:
            path = Path(candidate)
            if path.suffix.lower() not in SUPPORTED_EXTENSIONS or not path.is_file():
                return
            # Wait briefly for files copied from a camera or USB microscope to finish writing.
            time.sleep(0.5)
            try:
                version = path.stat().st_mtime_ns
                if self.processed_versions.get(path) == version:
                    return
                self.processed_versions[path] = version
                process_paths(
                    [path], output_dir,
                    invert_mask=args.invert,
                    crop_borders=not args.no_crop,
                    append_summary=True,
                )
            except Exception as error:  # Keep the watcher alive after one bad file.
                print(f"Failed to process {path.name}: {error}")

        def on_created(self, event):
            if not event.is_directory:
                self._process(event.src_path)

        def on_moved(self, event):
            if not event.is_directory:
                self._process(event.dest_path)

    observer = Observer()
    observer.schedule(ImageHandler(), str(watch_dir), recursive=True)
    observer.start()
    print(f"Watching: {watch_dir}\nOutput: {output_dir}\nPress Ctrl+C to stop.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        observer.stop()
    observer.join()


if __name__ == "__main__":
    main()
