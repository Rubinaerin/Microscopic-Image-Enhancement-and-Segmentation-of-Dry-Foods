import cv2
import numpy as np


class FoodQualityPipeline:
    """
    Classical image-processing pipeline for dry-food microscopic images.
    Workflow: RGB -> HSI -> histogram equalization -> Otsu thresholding -> morphology.
    """

    @staticmethod
    def rgb_to_hsi(image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Split an RGB image into HSI (Hue, Saturation, Intensity) channels."""
        img = image_rgb.astype(np.float32) / 255.0
        R, G, B = img[:, :, 0], img[:, :, 1], img[:, :, 2]

        # Intensity
        I = (R + G + B) / 3.0

        # Saturation
        min_rgb = np.minimum(np.minimum(R, G), B)
        rgb_sum = R + G + B
        S = np.zeros_like(rgb_sum)
        non_black = rgb_sum > 1e-6
        S[non_black] = 1.0 - (3.0 * min_rgb[non_black] / rgb_sum[non_black])
        S = np.clip(S, 0, 1)

        # Hue
        num = 0.5 * ((R - G) + (R - B))
        den = np.sqrt((R - G) ** 2 + (R - B) * (G - B)) + 1e-6
        theta = np.arccos(np.clip(num / den, -1.0, 1.0))

        H = np.where(B <= G, theta, 2 * np.pi - theta)
        H = H / (2 * np.pi)  # Normalize to the [0, 1] range.

        return H, S, I

    @staticmethod
    def enhance_intensity(intensity: np.ndarray) -> np.ndarray:
        """Apply histogram equalization to the intensity channel."""
        intensity_uint8 = np.clip(intensity * 255, 0, 255).astype(np.uint8)
        enhanced = cv2.equalizeHist(intensity_uint8)
        return enhanced

    @staticmethod
    def crop_black_borders(image_bgr: np.ndarray, threshold: int = 20) -> np.ndarray:
        """Remove predominantly black screenshot borders when they are present.

        A row or column is retained when more than half of its pixels are above
        the darkness threshold. The original image is returned if no valid crop
        can be determined.
        """
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        valid = gray > threshold
        cols = np.where(valid.mean(axis=0) > 0.5)[0]
        rows = np.where(valid.mean(axis=1) > 0.5)[0]

        if cols.size == 0 or rows.size == 0:
            return image_bgr

        return image_bgr[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]

    @staticmethod
    def apply_otsu(
        enhanced_img: np.ndarray, blur_ksize: int = 5, invert: bool = False
    ) -> np.ndarray:
        """Apply optional Gaussian blur followed by Otsu thresholding.

        Set ``invert`` when the relevant structures are darker than the background.
        """
        if blur_ksize > 1:
            # Gaussian kernels must have odd dimensions.
            k = blur_ksize if blur_ksize % 2 == 1 else blur_ksize + 1
            blurred = cv2.GaussianBlur(enhanced_img, (k, k), 0)
        else:
            blurred = enhanced_img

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

    def run(
        self,
        image_bgr: np.ndarray,
        blur_ksize: int = 5,
        open_ksize: int = 3,
        close_ksize: int = 5,
        invert_mask: bool = False,
        crop_borders: bool = True,
    ) -> dict[str, np.ndarray]:
        """Run the full pipeline and return the intermediate outputs."""
        if crop_borders:
            image_bgr = self.crop_black_borders(image_bgr)

        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        _, _, intensity = self.rgb_to_hsi(image_rgb)
        enhanced = self.enhance_intensity(intensity)
        otsu_mask = self.apply_otsu(
            enhanced, blur_ksize=blur_ksize, invert=invert_mask
        )
        final_mask = self.apply_morphology(
            otsu_mask, open_ksize=open_ksize, close_ksize=close_ksize
        )

        return {
            "original_rgb": image_rgb,
            "enhanced": enhanced,
            "otsu_mask": otsu_mask,
            "final_mask": final_mask,
        }
