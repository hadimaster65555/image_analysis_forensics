"""Copy-move detection for image forensics."""

import numpy as np
from PIL import Image
import cv2
from sklearn.cluster import DBSCAN


class CopyMoveAnalyzer:
    """Detect copy-move forgery using feature matching."""

    def __init__(self, min_matches=4):
        """Initialize copy-move detector.

        Args:
            min_matches: Minimum number of matching keypoints to flag as suspicious
        """
        self.min_matches = min_matches

    def analyze(self, image):
        """Detect copy-move forgery in image.

        Args:
            image: PIL Image or numpy array

        Returns:
            dict: Contains detection results and visualization
        """
        # Convert to numpy array
        if isinstance(image, Image.Image):
            img_array = np.array(image.convert("RGB"))
        else:
            img_array = image

        # Convert to grayscale
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        else:
            gray = img_array

        # Detect keypoints using ORB (faster than SIFT and patent-free)
        orb = cv2.ORB_create(nfeatures=5000)
        keypoints, descriptors = orb.detectAndCompute(gray, None)

        if descriptors is None or len(keypoints) < 10:
            return {
                "detection_map": Image.fromarray(img_array),
                "matches_found": 0,
                "suspicious": False,
                "clusters": 0,
                "message": "Not enough keypoints detected for analysis",
            }

        # Match descriptors using Brute-Force Hamming distance
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(descriptors, descriptors)

        # Filter out self-matches and find duplicate regions
        good_matches = []
        match_points = []

        for match in matches:
            if match.queryIdx != match.trainIdx:
                pt1 = keypoints[match.queryIdx].pt
                pt2 = keypoints[match.trainIdx].pt

                # Check distance - ignore matches that are too close (likely same region)
                dist = np.sqrt((pt1[0] - pt2[0]) ** 2 + (pt1[1] - pt2[1]) ** 2)
                if dist > 50:  # Minimum distance between matched regions
                    good_matches.append(match)
                    match_points.append([pt1[0], pt1[1], pt2[0], pt2[1]])

        if len(good_matches) < self.min_matches:
            return {
                "detection_map": Image.fromarray(img_array),
                "matches_found": len(good_matches),
                "suspicious": False,
                "clusters": 0,
                "message": f"Only {len(good_matches)} potential matches found",
            }

        # Cluster matches to find copy-move regions
        match_points = np.array(match_points)

        # Use DBSCAN to cluster spatially close matches
        try:
            clustering = DBSCAN(eps=30, min_samples=3).fit(match_points)
            labels = clustering.labels_
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        except:
            n_clusters = 0
            labels = np.array([-1] * len(match_points))

        # Create visualization
        detection_map = self._create_detection_visualization(
            img_array, keypoints, good_matches, match_points, labels
        )

        # Determine if suspicious
        suspicious = len(good_matches) >= self.min_matches and n_clusters > 0

        message = f"{len(good_matches)} matches found"
        if suspicious:
            message += f" - {n_clusters} suspicious regions detected"

        return {
            "detection_map": detection_map,
            "matches_found": len(good_matches),
            "suspicious": suspicious,
            "clusters": n_clusters,
            "message": message,
        }

    def _create_detection_visualization(
        self, img_array, keypoints, matches, match_points, labels
    ):
        """Create visualization of detected copy-move regions."""
        # Create a copy for drawing
        vis_img = img_array.copy()

        # Draw matches
        colors = [
            (255, 0, 0),
            (0, 255, 0),
            (0, 0, 255),
            (255, 255, 0),
            (255, 0, 255),
            (0, 255, 255),
        ]

        for i, match in enumerate(matches[:100]):  # Limit to 100 matches for clarity
            pt1 = tuple(map(int, keypoints[match.queryIdx].pt))
            pt2 = tuple(map(int, keypoints[match.trainIdx].pt))

            color = colors[i % len(colors)]

            # Draw circles at keypoints
            cv2.circle(vis_img, pt1, 5, color, 2)
            cv2.circle(vis_img, pt2, 5, color, 2)

            # Draw line between matches
            cv2.line(vis_img, pt1, pt2, color, 1)

        return Image.fromarray(vis_img)
