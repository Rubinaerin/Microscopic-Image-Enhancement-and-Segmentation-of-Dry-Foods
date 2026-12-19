import cv2
import numpy as np

from src.automation import image_paths_in, process_paths


def test_process_paths_writes_masks_and_summary(tmp_path):
    input_dir = tmp_path / "input"
    input_dir.mkdir()
    image_path = input_dir / "sample.png"
    cv2.imwrite(str(image_path), np.full((30, 30, 3), 150, dtype=np.uint8))

    paths = image_paths_in(input_dir)
    rows, csv_path = process_paths(paths, tmp_path / "output", crop_borders=False)

    assert len(rows) == 1
    assert csv_path.exists()
    assert (tmp_path / "output" / "masks" / "001_sample_mask.png").exists()


def test_process_paths_can_append_to_summary(tmp_path):
    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    cv2.imwrite(str(first), np.full((20, 20, 3), 80, dtype=np.uint8))
    cv2.imwrite(str(second), np.full((20, 20, 3), 180, dtype=np.uint8))

    output_dir = tmp_path / "output"
    process_paths([first], output_dir, crop_borders=False)
    rows, csv_path = process_paths(
        [second], output_dir, crop_borders=False, append_summary=True
    )

    assert len(rows) == 1
    assert len(csv_path.read_text(encoding="utf-8-sig").splitlines()) == 3
