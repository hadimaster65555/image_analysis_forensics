"""Noise pattern analysis for detecting image manipulation."""

import numpy as np
from PIL import Image
import cv2
from scipy import ndimage
from skimage import filters


class NoiseAnalyzer:
    """Analyze noise patterns to detect image tampering."""

    def __init__(self, block_size=32):
        """Initialize noise analyzer.

        Args:
            block_size: Size of blocks for local noise analysis
        """
        self.block_size = block_size

    def analyze(self, image):
        """Analyze noise patterns in image.

        Args:
            image: PIL Image or numpy array

        Returns:
            dict: Contains noise maps and statistics
        """
        # Convert to numpy array
        if isinstance(image, Image.Image):
            img_array = np.array(image.convert("RGB"))
        else:
            img_array = image

        # Convert to grayscale for analysis
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array

        # Apply high-pass filter to extract noise
        # Using Laplacian filter
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)

        # Apply Gaussian high-pass filter
        blurred = cv2.GaussianBlur(gray.astype(float), (5, 5), 0)
        noise_gaussian = gray.astype(float) - blurred

        # Median filter for impulse noise detection
        median = cv2.medianBlur(gray, 5)
        noise_median = np.abs(gray.astype(float) - median.astype(float))

        # Calculate local noise variance
        local_variance = self._calculate_local_variance(gray)

        # Detect noise inconsistencies
        inconsistency_map = self._detect_noise_inconsistency(local_variance)

        # Statistics
        statistics = {
            "mean_noise_laplacian": float(np.mean(np.abs(laplacian))),
            "std_noise_laplacian": float(np.std(laplacian)),
            "mean_noise_gaussian": float(np.mean(np.abs(noise_gaussian))),
            "std_noise_gaussian": float(np.std(noise_gaussian)),
            "mean_noise_median": float(np.mean(noise_median)),
            "noise_variance_mean": float(np.mean(local_variance)),
            "noise_variance_std": float(np.std(local_variance)),
            "max_variance_ratio": float(
                np.max(local_variance) / (np.mean(local_variance) + 1e-10)
            ),
        }

        # Check for suspicious patterns
        suspicious = []
        if statistics["max_variance_ratio"] > 5:
            suspicious.append(
                "High noise variance inconsistency detected - possible tampering"
            )
        if statistics["std_noise_gaussian"] > 20:
            suspicious.append(
                "High noise standard deviation - possible filtering or compression artifacts"
            )

        return {
            "noise_laplacian": self._normalize_for_display(np.abs(laplacian)),
            "noise_gaussian": self._normalize_for_display(np.abs(noise_gaussian)),
            "noise_median": self._normalize_for_display(noise_median),
            "local_variance": self._normalize_for_display(local_variance),
            "inconsistency_map": self._normalize_for_display(inconsistency_map),
            "statistics": statistics,
            "suspicious_indicators": suspicious,
        }

    def _calculate_local_variance(self, gray):
        """Calculate local noise variance using sliding window."""
        h, w = gray.shape
        variance_map = np.zeros((h, w))

        step = self.block_size // 2

        for y in range(0, h - self.block_size, step):
            for x in range(0, w - self.block_size, step):
                block = gray[y : y + self.block_size, x : x + self.block_size].astype(
                    float
                )
                # Apply high-pass filter to block
                block_highpass = block - cv2.GaussianBlur(block, (5, 5), 0)
                variance = np.var(block_highpass)
                variance_map[y : y + self.block_size, x : x + self.block_size] = (
                    variance
                )

        return variance_map

    def _detect_noise_inconsistency(self, variance_map):
        """Detect regions with inconsistent noise patterns."""
        # Normalize variance map
        vm_norm = (variance_map - np.min(variance_map)) / (
            np.max(variance_map) - np.min(variance_map) + 1e-10
        )

        # Detect outliers
        threshold = np.mean(vm_norm) + 2 * np.std(vm_norm)
        inconsistency = vm_norm > threshold

        return inconsistency.astype(float) * 255

    def _normalize_for_display(self, arr):
        """Normalize array for display as image."""
        arr = arr.astype(float)
        arr_min, arr_max = np.min(arr), np.max(arr)
        if arr_max > arr_min:
            arr = (arr - arr_min) / (arr_max - arr_min) * 255
        return Image.fromarray(arr.astype(np.uint8))
