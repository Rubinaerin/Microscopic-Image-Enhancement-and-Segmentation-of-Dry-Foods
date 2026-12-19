import cv2
import numpy as np

from src.pipeline import FoodQualityPipeline


def test_black_pixel_has_zero_saturation():
    black = np.zeros((1, 1, 3), dtype=np.uint8)
    _, saturation, _ = FoodQualityPipeline.rgb_to_hsi(black)
    assert saturation[0, 0] == 0


def test_crop_black_borders_removes_side_margins():
    image = np.zeros((10, 12, 3), dtype=np.uint8)
    image[:, 2:10] = 100
    cropped = FoodQualityPipeline.crop_black_borders(image)
    assert cropped.shape == (10, 8, 3)


def test_run_with_details_returns_qc_contract():
    image = np.full((40, 40, 3), 120, dtype=np.uint8)
    cv2.circle(image, (20, 20), 8, (240, 240, 240), -1)
    result = FoodQualityPipeline().run_with_details(image, crop_borders=False)
    assert {"original_rgb", "enhanced", "otsu_mask", "final_mask", "metrics", "regions"} <= result.keys()
    assert result["final_mask"].shape == image.shape[:2]
    assert "qc_status" in result["metrics"]
