"""Image Forensics Analysis Tool - Gradio Application."""

import gradio as gr
import numpy as np
from PIL import Image
import json
import os
from datetime import datetime

from src.analyzers.ela import ELAAnalyzer
from src.analyzers.metadata import MetadataAnalyzer
from src.analyzers.noise import NoiseAnalyzer
from src.analyzers.copy_move import CopyMoveAnalyzer
from src.analyzers.histogram import HistogramAnalyzer
from src.analyzers.deepfake import DeepfakeAnalyzer
from src.utils.image_utils import resize_if_needed

# Initialize analyzers
ela_analyzer = ELAAnalyzer()
metadata_analyzer = MetadataAnalyzer()
noise_analyzer = NoiseAnalyzer()
copy_move_analyzer = CopyMoveAnalyzer()
histogram_analyzer = HistogramAnalyzer()
deepfake_analyzer = DeepfakeAnalyzer()

# Cache for analysis results
analysis_cache = {}


def create_theme(dark_mode=True):
    """Create custom theme for the app."""
    if dark_mode:
        return gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="slate",
            neutral_hue="slate",
        )
    else:
        return gr.themes.Soft(
            primary_hue="blue",
            secondary_hue="slate",
            neutral_hue="gray",
        )


def analyze_image(image, progress=gr.Progress()):
    """Run all forensic analyses on the image."""
    if image is None:
        return [None] * 15 + ["Please upload an image to analyze."]

    # Resize if needed for performance
    image = resize_if_needed(image, max_size=1024)

    # Generate cache key
    cache_key = str(hash(image.tobytes()))

    if cache_key in analysis_cache:
        return analysis_cache[cache_key]

    progress(0, desc="Starting analysis...")

    # ELA Analysis
    progress(0.1, desc="Running Error Level Analysis...")
    ela_results = ela_analyzer.analyze(image)

    # Metadata Analysis
    progress(0.25, desc="Extracting metadata...")
    metadata_results = metadata_analyzer.analyze(image)

    # Noise Analysis
    progress(0.4, desc="Analyzing noise patterns...")
    noise_results = noise_analyzer.analyze(image)

    # Copy-Move Detection
    progress(0.55, desc="Detecting copy-move forgery...")
    copy_move_results = copy_move_analyzer.analyze(image)

    # Histogram Analysis
    progress(0.7, desc="Analyzing histograms...")
    histogram_results = histogram_analyzer.analyze(image)

    # Deepfake Detection
    progress(0.85, desc="Running deepfake detection...")
    deepfake_results = deepfake_analyzer.analyze(image)

    progress(1.0, desc="Analysis complete!")

    # Format metadata display
    metadata_text = format_metadata(metadata_results)

    # Format summary
    summary = generate_summary(
        ela_results,
        metadata_results,
        noise_results,
        copy_move_results,
        histogram_results,
        deepfake_results,
    )

    results = [
        image,  # Original
        ela_results["ela_image"],
        metadata_text,
        noise_results["noise_laplacian"],
        noise_results["local_variance"],
        copy_move_results["detection_map"],
        histogram_results["histogram_plot"],
        deepfake_results["message"],
        deepfake_results["confidence"]
        if deepfake_results["is_deepfake"] is not None
        else 0.5,
        json.dumps(
            {
                "ela": ela_results["statistics"],
                "metadata": {"has_exif": metadata_results["has_exif"]},
                "noise": noise_results["statistics"],
                "copy_move": {
                    "matches": copy_move_results["matches_found"],
                    "suspicious": copy_move_results["suspicious"],
                },
                "histogram": histogram_results["statistics"],
                "deepfake": {
                    "is_deepfake": deepfake_results["is_deepfake"],
                    "confidence": deepfake_results["confidence"],
                },
            },
            indent=2,
        ),
        ela_results["statistics"]["mean_error"],
        ela_results["statistics"]["max_error"],
        noise_results["statistics"]["noise_variance_mean"],
        copy_move_results["matches_found"],
        copy_move_results["suspicious"],
        summary,
    ]

    analysis_cache[cache_key] = results
    return results


def format_metadata(metadata):
    """Format metadata results for display."""
    lines = []

    if metadata.get("error"):
        return f"Error reading metadata: {metadata['error']}"

    lines.append("=" * 50)
    lines.append("METADATA ANALYSIS RESULTS")
    lines.append("=" * 50)
    lines.append("")

    # Camera info
    if metadata["camera_info"]:
        lines.append("📷 CAMERA INFORMATION")
        lines.append("-" * 30)
        for key, value in metadata["camera_info"].items():
            lines.append(f"  {key}: {value}")
        lines.append("")

    # GPS info
    if metadata["gps_info"].get("has_location"):
        lines.append("🌍 GPS LOCATION")
        lines.append("-" * 30)
        lines.append(f"  Latitude: {metadata['gps_info']['latitude']:.6f}")
        lines.append(f"  Longitude: {metadata['gps_info']['longitude']:.6f}")
        lines.append("")

    # Software info
    if metadata["software_info"]:
        lines.append("💻 SOFTWARE INFORMATION")
        lines.append("-" * 30)
        for key, value in metadata["software_info"].items():
            lines.append(f"  {key}: {value}")
        lines.append("")

    # Image properties
    if metadata["image_properties"]:
        lines.append("🖼️ IMAGE PROPERTIES")
        lines.append("-" * 30)
        for key, value in metadata["image_properties"].items():
            lines.append(f"  {key}: {value}")
        lines.append("")

    # Suspicious indicators
    if metadata["suspicious_indicators"]:
        lines.append("⚠️ SUSPICIOUS INDICATORS")
        lines.append("-" * 30)
        for indicator in metadata["suspicious_indicators"]:
            lines.append(f"  • {indicator}")
        lines.append("")

    if not metadata["has_exif"]:
        lines.append("ℹ️ No EXIF metadata found")
        lines.append("   This could indicate:")
        lines.append("   • Screenshot or digital capture")
        lines.append("   • Metadata intentionally stripped")
        lines.append("   • Image processed by social media")

    return "\n".join(lines)


def generate_summary(ela, metadata, noise, copy_move, histogram, deepfake):
    """Generate a summary report of all analyses."""
    lines = []
    lines.append("=" * 60)
    lines.append("IMAGE FORENSICS ANALYSIS SUMMARY")
    lines.append("=" * 60)
    lines.append(f"Analysis Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    lines.append("")

    suspicious_count = 0

    # Deepfake detection
    lines.append("🔍 DEEPFAKE DETECTION")
    lines.append("-" * 40)
    if deepfake["is_deepfake"] is not None:
        if deepfake["is_deepfake"]:
            lines.append(f"  Status: POTENTIAL DEEPFAKE/AI-GENERATED")
            lines.append(f"  Confidence: {deepfake['confidence']:.1%}")
            suspicious_count += 1
        else:
            lines.append(f"  Status: LIKELY AUTHENTIC")
            lines.append(f"  Confidence: {deepfake['confidence']:.1%}")
    else:
        lines.append("  Status: UNABLE TO ANALYZE")
    lines.append("")

    # ELA
    lines.append("📊 ERROR LEVEL ANALYSIS")
    lines.append("-" * 40)
    lines.append(f"  Mean Error: {ela['statistics']['mean_error']:.2f}")
    lines.append(f"  Max Error: {ela['statistics']['max_error']:.2f}")
    if ela["statistics"]["max_error"] > 50:
        lines.append("  ⚠️ High error levels detected")
        suspicious_count += 1
    else:
        lines.append("  ✓ Error levels within normal range")
    lines.append("")

    # Copy-move
    lines.append("🔄 COPY-MOVE DETECTION")
    lines.append("-" * 40)
    lines.append(f"  Matches Found: {copy_move['matches_found']}")
    if copy_move["suspicious"]:
        lines.append(f"  ⚠️ Suspicious: {copy_move['clusters']} regions flagged")
        suspicious_count += 1
    else:
        lines.append("  ✓ No suspicious copy-move patterns")
    lines.append("")

    # Noise
    lines.append("📡 NOISE ANALYSIS")
    lines.append("-" * 40)
    lines.append(f"  Mean Noise: {noise['statistics']['mean_noise_gaussian']:.2f}")
    if noise["suspicious_indicators"]:
        lines.append("  ⚠️ Suspicious patterns:")
        for ind in noise["suspicious_indicators"]:
            lines.append(f"    • {ind}")
        suspicious_count += 1
    else:
        lines.append("  ✓ Noise patterns appear natural")
    lines.append("")

    # Metadata
    lines.append("📝 METADATA CHECK")
    lines.append("-" * 40)
    if metadata["suspicious_indicators"]:
        lines.append("  ⚠️ Issues found:")
        for ind in metadata["suspicious_indicators"]:
            lines.append(f"    • {ind}")
        suspicious_count += 1
    else:
        lines.append("  ✓ Metadata appears consistent")
    lines.append("")

    # Overall verdict
    lines.append("=" * 60)
    if suspicious_count == 0:
        lines.append("✅ OVERALL VERDICT: IMAGE APPEARS AUTHENTIC")
    elif suspicious_count == 1:
        lines.append("⚠️ OVERALL VERDICT: MINOR SUSPICIOUS INDICATORS")
        lines.append("   Further investigation recommended")
    elif suspicious_count <= 3:
        lines.append("🚨 OVERALL VERDICT: MODERATE SUSPICIOUS INDICATORS")
        lines.append("   Image likely manipulated")
    else:
        lines.append("🔴 OVERALL VERDICT: HIGH SUSPICIOUS INDICATORS")
        lines.append("   Image likely forged or AI-generated")
    lines.append("=" * 60)

    return "\n".join(lines)


def toggle_theme(dark_mode):
    """Toggle between dark and light theme."""
    return create_theme(dark_mode)


def create_app():
    """Create and configure the Gradio application."""

    # Custom CSS for better appearance
    css = """
    .forensic-container {
        max-width: 1400px;
        margin: 0 auto;
    }
    .analysis-tabs {
        margin-top: 20px;
    }
    .summary-box {
        background: rgba(59, 130, 246, 0.1);
        border-radius: 8px;
        padding: 15px;
        margin-top: 20px;
    }
    """

    with gr.Blocks(
        theme=create_theme(dark_mode=True), css=css, title="Image Forensics Analyzer"
    ) as app:
        # Header
        gr.Markdown(
            """
            # 🔍 Image Forensics Analyzer
            
            **Advanced image authentication and manipulation detection**
            
            Upload an image to perform comprehensive forensic analysis including:
            - Error Level Analysis (ELA)
            - Metadata examination
            - Noise pattern analysis
            - Copy-move detection
            - Deepfake detection
            - Histogram analysis
            """
        )

        # Theme toggle
        with gr.Row():
            dark_mode_toggle = gr.Checkbox(
                label="Dark Mode", value=True, interactive=True
            )

        # Main content
        with gr.Row():
            # Input column
            with gr.Column(scale=1):
                gr.Markdown("### 📤 Upload Image")
                input_image = gr.Image(type="pil", label="Input Image", height=400)

                analyze_btn = gr.Button(
                    "🔬 Analyze Image", variant="primary", size="lg"
                )

                gr.Markdown("### 📋 Quick Stats")
                with gr.Row():
                    ela_mean = gr.Number(label="ELA Mean Error", interactive=False)
                    ela_max = gr.Number(label="ELA Max Error", interactive=False)
                with gr.Row():
                    noise_mean = gr.Number(label="Noise Mean", interactive=False)
                    copy_move_matches = gr.Number(
                        label="Copy-Move Matches", interactive=False
                    )

                copy_move_flag = gr.Checkbox(
                    label="Copy-Move Suspicious", interactive=False
                )

            # Output column
            with gr.Column(scale=2):
                gr.Markdown("### 🔍 Analysis Results")

                with gr.Tabs() as tabs:
                    # Original tab
                    with gr.TabItem("Original"):
                        original_output = gr.Image(label="Original Image")

                    # ELA tab
                    with gr.TabItem("ELA"):
                        ela_output = gr.Image(label="Error Level Analysis")
                        gr.Markdown("""
                        **Error Level Analysis (ELA)** highlights differences between the original image 
                        and a recompressed version. Brighter areas indicate potential manipulation.
                        """)

                    # Metadata tab
                    with gr.TabItem("Metadata"):
                        metadata_output = gr.Textbox(
                            label="Metadata Analysis", lines=20, interactive=False
                        )

                    # Noise tab
                    with gr.TabItem("Noise"):
                        with gr.Row():
                            noise_laplacian = gr.Image(label="Laplacian Noise")
                            noise_variance = gr.Image(label="Local Variance")
                        gr.Markdown("""
                        **Noise Analysis** examines PRNU (Photo Response Non-Uniformity) patterns. 
                        Inconsistent noise across regions may indicate tampering.
                        """)

                    # Copy-Move tab
                    with gr.TabItem("Copy-Move"):
                        copy_move_output = gr.Image(label="Copy-Move Detection")
                        gr.Markdown("""
                        **Copy-Move Detection** identifies duplicated regions within an image. 
                        Colored lines connect matching keypoints.
                        """)

                    # Histogram tab
                    with gr.TabItem("Histogram"):
                        histogram_output = gr.Image(label="Histogram Analysis")
                        gr.Markdown("""
                        **Histogram Analysis** shows the distribution of pixel values. 
                        Unusual patterns may indicate manipulation or filtering.
                        """)

                    # Deepfake tab
                    with gr.TabItem("Deepfake"):
                        deepfake_output = gr.Textbox(
                            label="Deepfake Detection Results",
                            lines=5,
                            interactive=False,
                        )
                        deepfake_confidence = gr.Slider(
                            minimum=0,
                            maximum=1,
                            label="Confidence Score",
                            interactive=False,
                        )
                        gr.Markdown("""
                        **Deepfake Detection** uses AI models to identify AI-generated or manipulated faces.
                        Results include probability scores and confidence metrics.
                        """)

                    # Raw Data tab
                    with gr.TabItem("Raw Data"):
                        raw_data_output = gr.Code(
                            label="Analysis Data (JSON)", language="json"
                        )

        # Summary section
        with gr.Row():
            with gr.Column():
                gr.Markdown("### 📊 Analysis Summary")
                summary_output = gr.Textbox(
                    label="Comprehensive Report", lines=30, interactive=False
                )

        # Footer
        gr.Markdown(
            """
            ---
            **Note:** This tool provides forensic analysis to help identify potential image manipulation. 
            Results should be interpreted by trained professionals. False positives and negatives are possible.
            
            **Privacy:** All analysis is performed locally. Images are not uploaded to any server.
            """
        )

        # Event handlers
        analyze_btn.click(
            fn=analyze_image,
            inputs=[input_image],
            outputs=[
                original_output,
                ela_output,
                metadata_output,
                noise_laplacian,
                noise_variance,
                copy_move_output,
                histogram_output,
                deepfake_output,
                deepfake_confidence,
                raw_data_output,
                ela_mean,
                ela_max,
                noise_mean,
                copy_move_matches,
                copy_move_flag,
                summary_output,
            ],
        )

        dark_mode_toggle.change(fn=toggle_theme, inputs=[dark_mode_toggle], outputs=[])

    return app


if __name__ == "__main__":
    app = create_app()
    app.launch(server_name="0.0.0.0", server_port=7860, share=False, show_error=True)
