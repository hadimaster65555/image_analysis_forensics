"""Error Level Analysis (ELA) for detecting image manipulation."""

import numpy as np
from PIL import Image
import io


class ELAAnalyzer:
    """Error Level Analysis analyzer for detecting JPEG compression artifacts."""

    def __init__(self, quality=95):
        """Initialize ELA analyzer.

        Args:
            quality: JPEG quality for recompression (default 95)
        """
        self.quality = quality

    def analyze(self, image):
        """Perform ELA on an image.

        Args:
            image: PIL Image or numpy array

        Returns:
            dict: Contains 'ela_image', 'error_map', 'statistics'
        """
        # Convert to PIL if needed
        if isinstance(image, np.ndarray):
            original = Image.fromarray(image)
        else:
            original = image.convert("RGB")

        # Save and recompress
        buffer = io.BytesIO()
        original.save(buffer, format="JPEG", quality=self.quality)
        buffer.seek(0)
        recompressed = Image.open(buffer)

        # Calculate error level
        original_array = np.array(original).astype(float)
        recompressed_array = np.array(recompressed).astype(float)

        # Error = absolute difference
        error = np.abs(original_array - recompressed_array)

        # Scale for visualization (multiply by 15 for better visibility)
        error_scaled = np.clip(error * 15, 0, 255).astype(np.uint8)

        # Create error map (grayscale)
        error_map = np.mean(error, axis=2).astype(np.uint8)

        # Calculate statistics
        statistics = {
            "mean_error": float(np.mean(error)),
            "max_error": float(np.max(error)),
            "std_error": float(np.std(error)),
            "quality_setting": self.quality,
        }

        return {
            "ela_image": Image.fromarray(error_scaled),
            "error_map": Image.fromarray(error_map, mode="L"),
            "statistics": statistics,
        }
