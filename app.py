"""Launch LocateAnything Image Chat."""

from __future__ import annotations

import argparse
import os

from locate_chat.cache import configure_project_cache
from locate_chat.inference import LocateAnythingEngine
from locate_chat.ui import CSS, create_demo, load_initial_image


configure_project_cache()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Have an ongoing conversation with NVIDIA LocateAnything about one image."
    )
    parser.add_argument(
        "--image",
        help="Optional image, single-page PDF, or folder to load at startup.",
    )
    parser.add_argument(
        "--model",
        default=os.getenv("LOCATEANYTHING_MODEL", "nvidia/LocateAnything-3B"),
        help="Hugging Face model ID or local model directory.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "cpu"],
        default=os.getenv("LOCATEANYTHING_DEVICE", "auto"),
        help="Inference device (default: auto).",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Web server bind address.")
    parser.add_argument("--port", type=int, default=7860, help="Web server port.")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio link.")
    parser.add_argument(
        "--no-browser", action="store_true", help="Do not open the browser automatically."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    initial_image = load_initial_image(args.image)
    engine = LocateAnythingEngine(args.model, args.device)
    demo = create_demo(engine, initial_image)
    demo.queue(default_concurrency_limit=1).launch(
        server_name=args.host,
        server_port=args.port,
        share=args.share,
        inbrowser=not args.no_browser,
        show_error=True,
        css=CSS,
    )


if __name__ == "__main__":
    main()
