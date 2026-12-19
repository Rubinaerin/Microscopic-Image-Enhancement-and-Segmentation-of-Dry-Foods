import cv2
import numpy as np


class FoodQualityPipeline:
    """
    Classical image-processing pipeline for dry-food microscopic images.
    Workflow: RGB -> HSI -> enhancement (HistEq/CLAHE) -> denoising -> Otsu -> morphology.
    """

    @staticmethod
    def rgb_to_hsi(image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Split an RGB image into HSI (Hue, Saturation, Intensity) channels."""
        img = image_rgb.astype(np.float32) / 255.0
        R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]

        I = (R + G + B) / 3.0

        min_rgb = np.minimum(np.minimum(R, G), B)
        rgb_sum = R + G + B
        S = np.zeros_like(rgb_sum)
        non_black = rgb_sum > 1e-6
        S[non_black] = 1.0 - (3.0 * min_rgb[non_black] / rgb_sum[non_black])
        S = np.clip(S, 0, 1)

        num = 0.5 * ((R - G) + (R - B))
        den = np.sqrt((R - G) ** 2 + (R - B) * (G - B)) + 1e-6
        theta = np.arccos(np.clip(num / den, -1.0, 1.0))

        H = np.where(B <= G, theta, 2 * np.pi - theta)
        H = H / (2 * np.pi)

        return H, S, I

    @staticmethod
    def enhance_intensity(
        intensity: np.ndarray,
        method: str = "histeq",
        clip_limit: float = 2.0,
        tile_grid_size: tuple[int, int] = (8, 8),
    ) -> np.ndarray:
        """Enhance intensity using Histogram Equalization, CLAHE, or no equalization."""
        gray = np.clip(intensity * 255, 0, 255).astype(np.uint8)
        mode = method.lower()
        if mode == "none":
            return gray
        if mode == "clahe":
            clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
            return clahe.apply(gray)
        return cv2.equalizeHist(gray)

    @staticmethod
    def denoise_image(
        image: np.ndarray,
        method: str = "gaussian",
        ksize: int = 5,
        bilateral_d: int = 9,
        sigma_color: float = 75.0,
        sigma_space: float = 75.0,
    ) -> np.ndarray:
        """Apply Gaussian, Median, or Bilateral filtering before thresholding."""
        mode = method.lower()
        if mode == "none" or ksize <= 1:
            return image
        k = ksize if ksize % 2 == 1 else ksize + 1
        if mode == "median":
            return cv2.medianBlur(image, k)
        if mode == "bilateral":
            return cv2.bilateralFilter(image, bilateral_d, sigma_color, sigma_space)
        return cv2.GaussianBlur(image, (k, k), 0)

    @staticmethod
    def crop_black_borders(image_bgr: np.ndarray, threshold: int = 20) -> np.ndarray:
        """Remove predominantly black screenshot borders when they are present."""
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        valid = gray > threshold
        cols = np.where(valid.mean(axis=0) > 0.5)[0]
        rows = np.where(valid.mean(axis=1) > 0.5)[0]

        if cols.size == 0 or rows.size == 0:
            return image_bgr

        return image_bgr[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]

    @staticmethod
    def apply_otsu(
        enhanced_img: np.ndarray,
        blur_ksize: int = 5,
        invert: bool = False,
        denoise_method: str = "gaussian",
    ) -> np.ndarray:
        """Apply optional denoising followed by Otsu thresholding."""
        blurred = FoodQualityPipeline.denoise_image(
            enhanced_img, method=denoise_method, ksize=blur_ksize
        )
        threshold_type = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
        _, binary_mask = cv2.threshold(blurred, 0, 255, threshold_type + cv2.THRESH_OTSU)
        return binary_mask

    @staticmethod
    def apply_morphology(
        binary_mask: np.ndarray, open_ksize: int = 3, close_ksize: int = 5
    ) -> np.ndarray:
        """Use opening to reduce isolated noise and closing to fill narrow gaps."""
        if open_ksize < 1 or close_ksize < 1:
            raise ValueError("Morphology kernel sizes must be at least 1.")
        if open_ksize % 2 == 0 or close_ksize % 2 == 0:
            raise ValueError("Morphology kernel sizes must be odd numbers.")

        kernel_open = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (open_ksize, open_ksize)
        )
        kernel_close = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (close_ksize, close_ksize)
        )

        opened = cv2.morphologyEx(binary_mask, cv2.MORPH_OPEN, kernel_open)
        closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, kernel_close)
        return closed

    @staticmethod
    def compute_metrics(
        final_mask: np.ndarray,
        min_area: int = 25,
        risk_threshold_pct: float = 5.0,
        invert_mask: bool = False,
    ) -> dict[str, object]:
        """Compute quantitative mask metrics and uncalibrated QC status."""
        mask_bool = final_mask > 0
        total_pixels = int(mask_bool.size)
        mask_pixels = int(mask_bool.sum())
        mask_pct = (mask_pixels / total_pixels * 100.0) if total_pixels else 0.0

        contours, _ = cv2.findContours(
            mask_bool.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        areas = [
            float(cv2.contourArea(c))
            for c in contours
            if cv2.contourArea(c) >= min_area
        ]
        largest_area = max(areas) if areas else 0.0
        largest_area_pct = (
            (largest_area / total_pixels * 100.0) if total_pixels else 0.0
        )

        status = "RISKLI" if mask_pct >= risk_threshold_pct else "UYGUN"
        return {
            "mask_mode": "dark_foreground" if invert_mask else "bright_foreground",
            "calibration_status": "uncalibrated_otsu",
            "anomaly_pixels": mask_pixels,
            "total_pixels": total_pixels,
            "anomaly_ratio_pct": round(mask_pct, 4),
            "contour_count": len(areas),
            "largest_contour_area": round(largest_area, 2),
            "largest_contour_pct": round(largest_area_pct, 4),
            "risk_threshold_pct": risk_threshold_pct,
            "qc_status": status,
        }
    
    @staticmethod
    def analyze_regions(
        image_rgb: np.ndarray,
        final_mask: np.ndarray,
        min_area: int = 25,
    ) -> list[dict[str, object]]:
        """Extract Hue, circularity, area, and basic rule-based anomaly category per region."""
        hue, _, intensity = FoodQualityPipeline.rgb_to_hsi(image_rgb)
        hue_deg = hue * 360.0
        intensity_u8 = np.clip(intensity * 255, 0, 255).astype(np.uint8)

        contours, _ = cv2.findContours(
            (final_mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        regions = []
        for idx, cnt in enumerate(contours, start=1):
            area = float(cv2.contourArea(cnt))
            if area < min_area:
                continue
            perimeter = float(cv2.arcLength(cnt, True))
            circularity = (
                4.0 * np.pi * area / (perimeter**2) if perimeter > 1e-6 else 0.0
            )

            region_mask = np.zeros(final_mask.shape, dtype=np.uint8)
            cv2.drawContours(region_mask, [cnt], -1, 255, thickness=-1)
            sel = region_mask > 0

            mean_hue = float(hue_deg[sel].mean()) if sel.any() else 0.0
            mean_intensity = float(intensity_u8[sel].mean()) if sel.any() else 0.0
            contrast_std = float(intensity_u8[sel].std()) if sel.any() else 0.0

            # Basit kural tabanlı skorlama (7. hafta başlangıç kategorizasyonu)
            if contrast_std > 45.0 and mean_intensity > 140:
                category = "Olası Küf / Tozlanma"
            elif circularity < 0.35 and area > 200:
                category = "Olası Yabancı Cisim / Çatlak"
            else:
                category = "Doğal Doku / Parlama"

            regions.append(
                {
                    "region_id": idx,
                    "area_px": round(area, 1),
                    "circularity": round(circularity, 3),
                    "mean_hue_deg": round(mean_hue, 1),
                    "mean_intensity": round(mean_intensity, 1),
                    "intensity_std": round(contrast_std, 1),
                    "category": category,
                }
            )

        return sorted(regions, key=lambda r: r["area_px"], reverse=True)

    def run_with_details(
        self,
        image_bgr: np.ndarray,
        blur_ksize: int = 5,
        open_ksize: int = 3,
        close_ksize: int = 5,
        invert_mask: bool = False,
        crop_borders: bool = True,
        enhance_method: str = "histeq",
        denoise_method: str = "gaussian",
        clip_limit: float = 2.0,
        risk_threshold_pct: float = 5.0,
        min_area: int = 25,
    ) -> dict[str, object]:
        """Run pipeline and return images, quantitative metrics, and region categories."""
        if crop_borders:
            image_bgr = self.crop_black_borders(image_bgr)

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        _, _, intensity = self.rgb_to_hsi(image_rgb)
        intensity_u8 = np.clip(intensity * 255, 0, 255).astype(np.uint8)
        enhanced = self.enhance_intensity(
            intensity, method=enhance_method, clip_limit=clip_limit
        )
        denoised = self.denoise_image(
            enhanced, method=denoise_method, ksize=blur_ksize
        )
        threshold_type = cv2.THRESH_BINARY_INV if invert_mask else cv2.THRESH_BINARY
        otsu_threshold, otsu_mask = cv2.threshold(
            denoised, 0, 255, threshold_type + cv2.THRESH_OTSU
        )
        final_mask = self.apply_morphology(
            otsu_mask, open_ksize=open_ksize, close_ksize=close_ksize
        )

        metrics = self.compute_metrics(
            final_mask,
            min_area=min_area,
            risk_threshold_pct=risk_threshold_pct,
            invert_mask=invert_mask,
        )
        regions = self.analyze_regions(image_rgb, final_mask, min_area=min_area)

        return {
            "original_rgb": image_rgb,
            "intensity": intensity_u8,
            "enhanced": enhanced,
            "otsu_threshold": float(otsu_threshold),
            "otsu_mask": otsu_mask,
            "final_mask": final_mask,
            "metrics": metrics,
            "regions": regions,
        }

    def run(
        self,
        image_bgr: np.ndarray,
        blur_ksize: int = 5,
        open_ksize: int = 3,
        close_ksize: int = 5,
        invert_mask: bool = False,
        crop_borders: bool = True,
    ) -> dict[str, np.ndarray]:
        """Backward-compatible entry point returning intermediate image arrays."""
        details = self.run_with_details(
            image_bgr=image_bgr,
            blur_ksize=blur_ksize,
            open_ksize=open_ksize,
            close_ksize=close_ksize,
            invert_mask=invert_mask,
            crop_borders=crop_borders,
        )
        return {
            "original_rgb": details["original_rgb"],
            "enhanced": details["enhanced"],
            "otsu_mask": details["otsu_mask"],
            "final_mask": details["final_mask"],
        }
