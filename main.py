"""Main entry point for Image Forensics Analyzer."""

from src.app import create_app

if __name__ == "__main__":
    app = create_app()
    app.launch(server_name="0.0.0.0", server_port=7860, share=False, show_error=True)
