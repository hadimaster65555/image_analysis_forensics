# Image Forensics Tool

## Quick Start

```bash
# Run the application
uv run python main.py

# Access at: http://localhost:7860
```

## Features Implemented

✅ **Error Level Analysis (ELA)** - Detects JPEG compression artifacts  
✅ **Metadata Extraction** - Full EXIF, GPS, camera, and software analysis  
✅ **Noise Pattern Analysis** - PRNU-based detection of noise inconsistencies  
✅ **Copy-Move Detection** - ORB feature matching for duplicated regions  
✅ **Histogram Analysis** - Statistical analysis with Benford's Law check  
✅ **Deepfake Detection** - Multi-indicator AI manipulation detection  
✅ **Dark/Light Theme** - Toggle between themes  
✅ **Comprehensive Report** - Summary with verdict and statistics  

## File Structure

```
image_analysis_forensics/
├── src/
│   ├── app.py                    # Main Gradio application
│   ├── analyzers/
│   │   ├── ela.py               # Error Level Analysis
│   │   ├── metadata.py          # Metadata extraction
│   │   ├── noise.py             # Noise pattern analysis
│   │   ├── copy_move.py         # Copy-move detection
│   │   ├── histogram.py         # Histogram analysis
│   │   └── deepfake.py          # Deepfake detection
│   └── utils/
│       └── image_utils.py       # Image utilities
├── main.py                       # Entry point
├── PLAN.md                       # Development plan
├── QUICKSTART.md                 # This file
├── pyproject.toml               # Dependencies
└── README.md                    # Documentation
```

## Usage

1. **Upload Image** - Click the upload area or drag & drop
2. **Click "Analyze Image"** - Wait for processing
3. **Review Results** - Navigate through tabs:
   - **Original**: View uploaded image
   - **ELA**: Error level analysis visualization
   - **Metadata**: Camera info, GPS, software history
   - **Noise**: Noise pattern maps
   - **Copy-Move**: Duplicated regions detection
   - **Histogram**: Pixel distribution analysis
   - **Deepfake**: AI manipulation detection
   - **Raw Data**: JSON export of all statistics
4. **Check Summary** - Overall verdict at bottom

## Interpretation Guide

### ELA (Error Level Analysis)
- **Bright areas** = Potential manipulation
- **Uniform dark** = Likely authentic
- **Artifacts** = JPEG compression inconsistencies

### Metadata
- **Missing EXIF** = Possible screenshot or processed
- **Software tags** = Photoshop/GIMP indicate editing
- **Date mismatches** = Timeline inconsistencies

### Noise Analysis
- **Inconsistent variance** = Possible splicing
- **Uniform noise** = Possible filtering

### Copy-Move
- **Colored lines** = Matching regions
- **Multiple clusters** = Likely forgery

### Deepfake Detection
- **Composite score** based on:
  - Lighting consistency
  - Blur patterns
  - Boundary artifacts
  - Noise naturalness
  - Compression artifacts

## Technical Details

- **Python**: 3.13.3
- **Framework**: Gradio 6.5.1
- **Deepfake Detection**: Custom multi-indicator analysis
- **Processing**: All local, no cloud uploads
- **Performance**: Images auto-resized to 1024px max

## Development Status

All planned Phase 1-3 features implemented. Export functionality (PDF/JSON) is pending (low priority).

## License

MIT License - See README.md for details
