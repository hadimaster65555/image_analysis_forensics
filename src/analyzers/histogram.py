"""Histogram analysis for image forensics."""

import numpy as np
from PIL import Image
import matplotlib

matplotlib.use("Agg")  # Use non-interactive backend
import matplotlib.pyplot as plt
import io


class HistogramAnalyzer:
    """Analyze image histograms to detect manipulation."""

    def analyze(self, image):
        """Analyze histogram of image.

        Args:
            image: PIL Image or numpy array

        Returns:
            dict: Contains histogram plot and statistics
        """
        # Convert to numpy array
        if isinstance(image, Image.Image):
            img_array = np.array(image.convert("RGB"))
        else:
            img_array = image

        # Calculate histograms
        if len(img_array.shape) == 3:
            # RGB image
            r_hist = np.histogram(img_array[:, :, 0], bins=256, range=(0, 256))[0]
            g_hist = np.histogram(img_array[:, :, 1], bins=256, range=(0, 256))[0]
            b_hist = np.histogram(img_array[:, :, 2], bins=256, range=(0, 256))[0]

            # Grayscale histogram
            gray = np.mean(img_array, axis=2).astype(np.uint8)
            gray_hist = np.histogram(gray, bins=256, range=(0, 256))[0]
        else:
            # Grayscale
            gray_hist = np.histogram(img_array, bins=256, range=(0, 256))[0]
            r_hist = g_hist = b_hist = gray_hist
            gray = img_array

        # Calculate statistics
        statistics = {
            "mean_r": float(np.mean(img_array[:, :, 0]))
            if len(img_array.shape) == 3
            else float(np.mean(img_array)),
            "mean_g": float(np.mean(img_array[:, :, 1]))
            if len(img_array.shape) == 3
            else float(np.mean(img_array)),
            "mean_b": float(np.mean(img_array[:, :, 2]))
            if len(img_array.shape) == 3
            else float(np.mean(img_array)),
            "std_r": float(np.std(img_array[:, :, 0]))
            if len(img_array.shape) == 3
            else float(np.std(img_array)),
            "std_g": float(np.std(img_array[:, :, 1]))
            if len(img_array.shape) == 3
            else float(np.std(img_array)),
            "std_b": float(np.std(img_array[:, :, 2]))
            if len(img_array.shape) == 3
            else float(np.std(img_array)),
            "entropy": self._calculate_entropy(gray_hist),
        }

        # Check for suspicious patterns
        suspicious = []

        # Check for spikes (possible manipulation)
        if np.max(r_hist) > np.mean(r_hist) * 10:
            suspicious.append("Red channel shows unusual spike patterns")
        if np.max(g_hist) > np.mean(g_hist) * 10:
            suspicious.append("Green channel shows unusual spike patterns")
        if np.max(b_hist) > np.mean(b_hist) * 10:
            suspicious.append("Blue channel shows unusual spike patterns")

        # Check for quantization artifacts
        non_zero_bins = np.sum(gray_hist > 0)
        if non_zero_bins < 100:
            suspicious.append("Image appears heavily compressed or posterized")

        # Check for first-digit distribution (Benford's Law analysis)
        benford_deviation = self._check_benford_law(gray_hist)
        if benford_deviation > 0.3:
            suspicious.append("Histogram distribution deviates from natural patterns")

        # Create histogram plot
        histogram_plot = self._create_histogram_plot(r_hist, g_hist, b_hist, gray_hist)

        return {
            "histogram_plot": histogram_plot,
            "statistics": statistics,
            "suspicious_indicators": suspicious,
            "benford_deviation": benford_deviation,
        }

    def _calculate_entropy(self, histogram):
        """Calculate Shannon entropy of histogram."""
        # Normalize histogram
        prob = histogram / (np.sum(histogram) + 1e-10)
        # Remove zeros
        prob = prob[prob > 0]
        # Calculate entropy
        entropy = -np.sum(prob * np.log2(prob + 1e-10))
        return float(entropy)

    def _check_benford_law(self, histogram):
        """Check deviation from Benford's Law (natural first-digit distribution)."""
        # Get first digits of non-zero histogram values
        first_digits = []
        for count in histogram:
            if count > 0:
                first_digit = int(str(count)[0])
                first_digits.append(first_digit)

        if len(first_digits) < 10:
            return 0.0

        # Calculate distribution
        first_digits = np.array(first_digits)
        observed = np.array([np.sum(first_digits == d) for d in range(1, 10)])
        observed = observed / np.sum(observed)

        # Benford's Law expected distribution
        expected = np.log10(1 + 1 / np.arange(1, 10))

        # Calculate deviation
        deviation = np.mean(np.abs(observed - expected))

        return float(deviation)

    def _create_histogram_plot(self, r_hist, g_hist, b_hist, gray_hist):
        """Create matplotlib histogram plot."""
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle("Image Histogram Analysis", fontsize=14, fontweight="bold")

        # RGB channels
        ax = axes[0, 0]
        ax.plot(r_hist, color="red", label="Red", alpha=0.7)
        ax.plot(g_hist, color="green", label="Green", alpha=0.7)
        ax.plot(b_hist, color="blue", label="Blue", alpha=0.7)
        ax.set_title("RGB Channels")
        ax.set_xlabel("Pixel Value")
        ax.set_ylabel("Frequency")
        ax.legend()
        ax.grid(True, alpha=0.3)

        # Grayscale
        ax = axes[0, 1]
        ax.bar(range(256), gray_hist, color="gray", alpha=0.7)
        ax.set_title("Luminance (Grayscale)")
        ax.set_xlabel("Pixel Value")
        ax.set_ylabel("Frequency")
        ax.grid(True, alpha=0.3)

        # Cumulative distribution
        ax = axes[1, 0]
        cumsum = np.cumsum(gray_hist) / np.sum(gray_hist)
        ax.plot(cumsum, color="black")
        ax.set_title("Cumulative Distribution")
        ax.set_xlabel("Pixel Value")
        ax.set_ylabel("Cumulative Probability")
        ax.grid(True, alpha=0.3)

        # Channel comparison
        ax = axes[1, 1]
        x = np.arange(256)
        ax.fill_between(x, r_hist, alpha=0.3, color="red", label="Red")
        ax.fill_between(x, g_hist, alpha=0.3, color="green", label="Green")
        ax.fill_between(x, b_hist, alpha=0.3, color="blue", label="Blue")
        ax.set_title("Channel Overlay")
        ax.set_xlabel("Pixel Value")
        ax.set_ylabel("Frequency")
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()

        # Save to buffer
        buf = io.BytesIO()
        plt.savefig(buf, format="png", dpi=100, bbox_inches="tight")
        buf.seek(0)
        plt.close()

        return Image.open(buf)
