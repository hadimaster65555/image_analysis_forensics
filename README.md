# Image Forensics Analyzer

An advanced image forensics tool built with Python and Gradio for detecting image manipulation, deepfakes, and digital forgeries.

## Features

- **Error Level Analysis (ELA)** - Detect JPEG compression artifacts and manipulation
- **Metadata Extraction** - Analyze EXIF data, camera info, GPS, and software history
- **Noise Pattern Analysis** - PRNU-based detection of noise inconsistencies
- **Copy-Move Detection** - Identify duplicated regions using feature matching
- **Histogram Analysis** - Statistical analysis of pixel distributions
- **Deepfake Detection** - AI-powered detection of AI-generated or manipulated faces
- **Dark/Light Theme** - Customizable UI theme

## Requirements

- Python 3.13+
- uv package manager

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd image_analysis_forensics

# Install dependencies with uv
uv sync
```

## Usage

```bash
# Run the application
uv run python main.py
```

Then open your browser to `http://localhost:7860`

## Analysis Types

### Error Level Analysis (ELA)
Highlights differences between the original image and a recompressed version. Brighter areas indicate potential manipulation.

### Metadata Analysis
Examines EXIF data for:
- Camera make and model
- GPS location information
- Software editing history
- Date/time inconsistencies

### Noise Analysis
Uses PRNU (Photo Response Non-Uniformity) patterns to detect:
- Inconsistent noise across regions
- Filtering artifacts
- Compression anomalies

### Copy-Move Detection
Identifies duplicated regions within an image using ORB feature matching.

### Deepfake Detection
Uses pretrained EfficientNet-B4 model (FaceForensics++) to detect:
- AI-generated faces
- Face manipulation
- Deepfake artifacts

### Histogram Analysis
Shows pixel value distributions and detects:
- Unusual spikes
- Quantization artifacts
- Deviation from natural patterns

## Project Structure

```
image_analysis_forensics/
├── src/
│   ├── app.py                 # Gradio application
│   ├── analyzers/
│   │   ├── ela.py            # Error Level Analysis
│   │   ├── metadata.py       # Metadata extraction
│   │   ├── noise.py          # Noise pattern analysis
│   │   ├── copy_move.py      # Copy-move detection
│   │   ├── histogram.py      # Histogram analysis
│   │   └── deepfake.py       # Deepfake detection
│   └── utils/
│       └── image_utils.py    # Image processing utilities
├── main.py                    # Entry point
├── pyproject.toml            # Dependencies
└── README.md
```

## Dependencies

- gradio >= 5.0.0
- opencv-python >= 4.9.0
- pillow >= 11.0.0
- torch >= 2.2.0
- torchvision >= 0.17.0
- transformers >= 4.40.0
- scikit-image >= 0.23.0
- scikit-learn >= 1.4.0
- scipy >= 1.12.0
- matplotlib >= 3.8.0
- exifread >= 3.0.0
- piexif >= 1.1.3
- reportlab >= 4.0.0
- numpy >= 1.26.0

## License

MIT License

## Disclaimer

This tool provides forensic analysis to help identify potential image manipulation. Results should be interpreted by trained professionals. False positives and negatives are possible.

**Privacy:** All analysis is performed locally. Images are not uploaded to any server.
