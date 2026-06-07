"""Metadata extraction for image forensics."""

import io
from PIL import Image, ExifTags
import piexif
import exifread


class MetadataAnalyzer:
    """Extract and analyze image metadata."""

    def analyze(self, image):
        """Extract metadata from image.

        Args:
            image: PIL Image or bytes/file path

        Returns:
            dict: Contains all extracted metadata
        """
        if isinstance(image, str):
            # File path
            with open(image, "rb") as f:
                return self._analyze_bytes(f.read())
        elif isinstance(image, bytes):
            return self._analyze_bytes(image)
        else:
            # PIL Image
            buffer = io.BytesIO()
            image.save(buffer, format="PNG")
            return self._analyze_bytes(buffer.getvalue())

    def _analyze_bytes(self, image_bytes):
        """Analyze image from bytes."""
        results = {
            "has_exif": False,
            "camera_info": {},
            "gps_info": {},
            "image_properties": {},
            "software_info": {},
            "suspicious_indicators": [],
            "raw_metadata": {},
        }

        try:
            # Using exifread for detailed EXIF extraction
            tags = exifread.process_file(io.BytesIO(image_bytes))

            if tags:
                results["has_exif"] = True
                results["raw_metadata"] = {str(k): str(v) for k, v in tags.items()}

                # Camera info
                camera_fields = [
                    "Image Make",
                    "Image Model",
                    "EXIF LensModel",
                    "EXIF LensMake",
                    "EXIF FNumber",
                    "EXIF ExposureTime",
                    "EXIF ISOSpeedRatings",
                    "EXIF FocalLength",
                ]
                for field in camera_fields:
                    if field in tags:
                        results["camera_info"][field] = str(tags[field])

                # GPS info
                if "GPS GPSLatitude" in tags and "GPS GPSLongitude" in tags:
                    lat = self._convert_gps(
                        tags["GPS GPSLatitude"], tags.get("GPS GPSLatitudeRef", "N")
                    )
                    lon = self._convert_gps(
                        tags["GPS GPSLongitude"], tags.get("GPS GPSLongitudeRef", "E")
                    )
                    results["gps_info"] = {
                        "latitude": lat,
                        "longitude": lon,
                        "has_location": True,
                    }

                # Software info
                software_fields = ["Image Software", "EXIF MakerNote"]
                for field in software_fields:
                    if field in tags:
                        results["software_info"][field] = str(tags[field])

                # Image properties
                prop_fields = [
                    "Image ImageWidth",
                    "Image ImageLength",
                    "EXIF ExifImageWidth",
                    "EXIF ExifImageLength",
                ]
                for field in prop_fields:
                    if field in tags:
                        results["image_properties"][field] = str(tags[field])

                # Check suspicious indicators
                if "Image Software" in tags:
                    software = str(tags["Image Software"]).lower()
                    if any(
                        ed in software
                        for ed in ["photoshop", "gimp", "paint", "editor"]
                    ):
                        results["suspicious_indicators"].append(
                            f"Edited with: {tags['Image Software']}"
                        )

                if "EXIF DateTimeOriginal" in tags and "Image DateTime" in tags:
                    if tags["EXIF DateTimeOriginal"] != tags["Image DateTime"]:
                        results["suspicious_indicators"].append(
                            "Date mismatch between EXIF and image metadata"
                        )
            else:
                results["suspicious_indicators"].append(
                    "No EXIF metadata found - possible screenshot or stripped metadata"
                )

        except Exception as e:
            results["error"] = str(e)

        return results

    def _convert_gps(self, gps_coord, ref):
        """Convert GPS coordinates to decimal degrees."""
        degrees = float(gps_coord.values[0].num) / float(gps_coord.values[0].den)
        minutes = float(gps_coord.values[1].num) / float(gps_coord.values[1].den)
        seconds = float(gps_coord.values[2].num) / float(gps_coord.values[2].den)

        decimal = degrees + minutes / 60 + seconds / 3600
        if ref in ["S", "W"]:
            decimal = -decimal
        return decimal
