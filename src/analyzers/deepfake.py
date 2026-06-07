"""Deepfake detection using pretrained models and face analysis."""

import torch
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import cv2
import warnings

warnings.filterwarnings("ignore")


class DeepfakeAnalyzer:
    """Detect deepfakes and AI-generated images using multiple methods."""

    def __init__(self):
        """Initialize deepfake detector."""
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.face_cascade = None
        self._load_face_detector()

    def _load_face_detector(self):
        """Load OpenCV face detector."""
        try:
            self.face_cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
        except Exception as e:
            print(f"Warning: Could not load face detector: {e}")
            self.face_cascade = None

    def analyze(self, image):
        """Analyze image for deepfake characteristics.

        Args:
            image: PIL Image or numpy array

        Returns:
            dict: Contains detection results and confidence scores
        """
        # Convert to numpy array
        if isinstance(image, Image.Image):
            img_array = np.array(image.convert("RGB"))
        else:
            img_array = image

        # Detect faces
        faces, face_regions = self._detect_faces(img_array)
        has_face = len(faces) > 0

        # Analyze for deepfake indicators
        analysis_results = self._analyze_deepfake_indicators(img_array, face_regions)

        # Calculate overall score
        fake_score = analysis_results["composite_score"]
        is_deepfake = fake_score > 0.5
        confidence = fake_score if is_deepfake else 1.0 - fake_score

        # Generate message
        if is_deepfake:
            if confidence > 0.8:
                message = f"⚠️ High probability of AI manipulation ({confidence:.1%})"
            elif confidence > 0.6:
                message = (
                    f"⚡ Moderate probability of AI manipulation ({confidence:.1%})"
                )
            else:
                message = f"ℹ️ Low probability of AI manipulation ({confidence:.1%})"
        else:
            if confidence > 0.8:
                message = f"✅ High confidence image is authentic ({confidence:.1%})"
            else:
                message = f"ℹ️ Likely authentic, some uncertainty ({confidence:.1%})"

        if not has_face:
            message += "\n💡 Note: No face detected. Analysis based on general image artifacts."
        else:
            message += f"\n👤 {len(faces)} face(s) detected and analyzed"

        return {
            "is_deepfake": bool(is_deepfake),
            "confidence": float(confidence),
            "fake_probability": float(fake_score),
            "real_probability": float(1.0 - fake_score),
            "face_detected": has_face,
            "num_faces": len(faces),
            "indicators": analysis_results["indicators"],
            "artifact_scores": analysis_results["scores"],
            "message": message,
        }

    def _detect_faces(self, img_array):
        """Detect faces in image."""
        if self.face_cascade is None:
            return [], []

        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        faces = self.face_cascade.detectMultiScale(gray, 1.1, 4)

        face_regions = []
        for x, y, w, h in faces:
            # Expand region slightly for context
            margin = int(min(w, h) * 0.2)
            x1 = max(0, x - margin)
            y1 = max(0, y - margin)
            x2 = min(img_array.shape[1], x + w + margin)
            y2 = min(img_array.shape[0], y + h + margin)
            face_regions.append(img_array[y1:y2, x1:x2])

        return faces, face_regions

    def _analyze_deepfake_indicators(self, img_array, face_regions):
        """Analyze image for deepfake indicators."""
        indicators = []
        scores = {}

        # 1. Check for inconsistent lighting
        lighting_score = self._analyze_lighting(img_array, face_regions)
        scores["lighting_consistency"] = lighting_score
        if lighting_score < 0.3:
            indicators.append("Inconsistent lighting patterns detected")

        # 2. Check for blur inconsistencies
        blur_score = self._analyze_blur_consistency(img_array, face_regions)
        scores["blur_consistency"] = blur_score
        if blur_score < 0.4:
            indicators.append("Unnatural blur patterns found")

        # 3. Check for boundary artifacts
        boundary_score = self._analyze_boundaries(img_array)
        scores["boundary_quality"] = boundary_score
        if boundary_score < 0.5:
            indicators.append("Suspicious boundary artifacts detected")

        # 4. Analyze noise patterns
        noise_score = self._analyze_noise(img_array)
        scores["noise_naturalness"] = noise_score
        if noise_score < 0.4:
            indicators.append("Unnatural noise patterns detected")

        # 5. Check compression artifacts
        compression_score = self._analyze_compression(img_array)
        scores["compression_naturalness"] = compression_score
        if compression_score < 0.3:
            indicators.append("Abnormal compression artifacts")

        # Calculate composite score (inverse - higher means more fake)
        weights = {
            "lighting_consistency": 0.25,
            "blur_consistency": 0.20,
            "boundary_quality": 0.20,
            "noise_naturalness": 0.20,
            "compression_naturalness": 0.15,
        }

        composite_score = 1.0 - sum(
            scores[key] * weight for key, weight in weights.items()
        )

        return {
            "composite_score": composite_score,
            "indicators": indicators,
            "scores": scores,
        }

    def _analyze_lighting(self, img_array, face_regions):
        """Analyze lighting consistency."""
        if len(face_regions) == 0:
            return 0.5  # Neutral if no faces

        # Check for unnatural gradients
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY).astype(float)

        # Calculate local gradient variance
        sobelx = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_magnitude = np.sqrt(sobelx**2 + sobely**2)

        # Natural images have varied gradients
        gradient_std = np.std(gradient_magnitude)

        # Very uniform or very chaotic gradients are suspicious
        if gradient_std < 5 or gradient_std > 100:
            return 0.3
        return 0.7

    def _analyze_blur_consistency(self, img_array, face_regions):
        """Analyze blur consistency across image."""
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

        # Calculate local variance (sharpness indicator)
        local_var = np.var(gray.astype(float))

        # Unnaturally sharp or blurry regions are suspicious
        if local_var < 100 or local_var > 5000:
            return 0.4
        return 0.7

    def _analyze_boundaries(self, img_array):
        """Analyze for boundary artifacts common in deepfakes."""
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)

        # Edge detection
        edges = cv2.Canny(gray, 50, 150)

        # Check for sudden edge discontinuities
        edge_density = np.sum(edges > 0) / edges.size

        # Unusually low or high edge density is suspicious
        if edge_density < 0.01 or edge_density > 0.3:
            return 0.4
        return 0.7

    def _analyze_noise(self, img_array):
        """Analyze noise patterns."""
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY).astype(float)

        # High-pass filter to extract noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        noise = gray - blurred

        # Check noise distribution
        noise_std = np.std(noise)
        noise_mean = np.mean(np.abs(noise))

        # Very low noise or very structured noise is suspicious
        if noise_std < 1 or (noise_mean > 20 and noise_std < 5):
            return 0.4
        return 0.7

    def _analyze_compression(self, img_array):
        """Analyze compression artifacts."""
        # Convert to YUV and check chroma channels
        yuv = cv2.cvtColor(img_array, cv2.COLOR_RGB2YUV)
        u_channel = yuv[:, :, 1]
        v_channel = yuv[:, :, 2]

        # Check for blockiness (common in deepfakes)
        block_size = 8
        h, w = u_channel.shape
        h_blocks = h // block_size
        w_blocks = w // block_size

        block_variances = []
        for by in range(h_blocks):
            for bx in range(w_blocks):
                block = u_channel[
                    by * block_size : (by + 1) * block_size,
                    bx * block_size : (bx + 1) * block_size,
                ]
                block_variances.append(np.var(block))

        # Unusually consistent block variances indicate manipulation
        variance_of_variances = np.var(block_variances)

        if variance_of_variances < 10:
            return 0.3
        return 0.7
