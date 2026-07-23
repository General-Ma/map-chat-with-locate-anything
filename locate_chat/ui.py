"""Gradio application for an ongoing conversation about one image."""

from __future__ import annotations

import html
from pathlib import Path
import threading
import time
from typing import Any

import gradio as gr
from PIL import Image

from .annotations import (
    annotate_image,
    format_answer,
    normalise_image,
    parse_detections,
    resize_for_inference,
)
from .inference import LocateAnythingEngine, Turn
from .prompts import plan_prompt
from .tiling import deduplicate_detections, make_tiles, remap_detections


APP_NAME = "MapChatWithLocateAnything"

WELCOME = (
    "Load an image, then ask a question. I can discuss visible content and draw "
    "locations returned by LocateAnything. Try **Locate all buildings** or "
    "**Describe this image**."
)

CSS = """
.gradio-container { max-width: 1500px !important; }
.hero { border-left: 5px solid #76b900; padding-left: 18px; margin-bottom: 8px; }
.hero h1 { margin-bottom: 2px; }
.hint { color: #64748b; font-size: 0.93rem; }
#question textarea { font-size: 1rem; }
"""


def _initial_chat(image_loaded: bool = False) -> list[dict[str, str]]:
    message = WELCOME
    if image_loaded:
        message = "Image loaded and conversation reset. " + message
    return [{"role": "assistant", "content": message}]


def _empty_state() -> dict[str, Any]:
    return {"turns": []}


def _on_image_change(image: Image.Image | None):
    if image is None:
        return None, _initial_chat(), _empty_state(), "No image loaded."
    try:
        image = normalise_image(image)
    except Exception as exc:
        return None, _initial_chat(), _empty_state(), f"Could not read image: {exc}"
    status = f"Ready · original image {image.width} × {image.height} px · conversation reset."
    return image, _initial_chat(True), _empty_state(), status


def _turns_from_state(state: dict[str, Any] | None) -> list[Turn]:
    values = (state or {}).get("turns", [])
    return [Turn(str(item["question"]), str(item["raw_answer"])) for item in values]


def _friendly_error(exc: Exception) -> str:
    message = str(exc).strip() or type(exc).__name__
    lower = message.lower()
    if "out of memory" in lower:
        return message
    if "401" in lower or "403" in lower or "gated" in lower:
        return "Hugging Face denied model access. See the HF_TOKEN instructions in README.md."
    if "connection" in lower or "resolve" in lower or "offline" in lower:
        return "The model could not be downloaded. Check the internet connection and try again."
    return message


def schedule_server_shutdown(
    engine: LocateAnythingEngine, demo: gr.Blocks, delay: float = 1.0
) -> str:
    """Acknowledge the request, then release resources and stop Gradio."""

    def close_server() -> None:
        try:
            engine.unload()
        finally:
            demo.close(verbose=False)

    timer = threading.Timer(delay, close_server)
    timer.start()
    return "Shutting down server and releasing GPU memory…"


def create_demo(
    engine: LocateAnythingEngine, initial_image: Image.Image | None = None
) -> gr.Blocks:
    initial_image = normalise_image(initial_image) if initial_image is not None else None
    initial_state = _empty_state()

    def shutdown_server(armed: bool):
        if not armed:
            return True, "Shutdown armed. Click **Shut down server** again to confirm."
        return False, schedule_server_shutdown(engine, demo)

    def ask(
        question: str,
        image: Image.Image | None,
        chat: list[dict[str, Any]] | None,
        state: dict[str, Any] | None,
        generation_mode: str,
        spatial_search: str,
        maximum_dimension: int,
        max_new_tokens: int,
        temperature: float,
    ):
        question = (question or "").strip()
        chat = list(chat or _initial_chat(image is not None))
        if not question:
            return "", chat, image, state or _empty_state(), "Enter a question first."
        chat.append({"role": "user", "content": question})
        if image is None:
            chat.append({"role": "assistant", "content": "Please load an image first."})
            return "", chat, None, state or _empty_state(), "No image loaded."

        started = time.perf_counter()
        prior_turns = _turns_from_state(state)
        prompt_plan = plan_prompt(question)
        selected_mode = generation_mode
        if generation_mode == "auto":
            selected_mode = "hybrid" if prompt_plan.spatial else "slow"
        try:
            if prompt_plan.spatial:
                tiles = make_tiles(
                    image, int(maximum_dimension), mode=spatial_search, max_tiles=6
                )
                raw_answers: list[str] = []
                detections = []
                runtime_values: list[str] = []
                for tile in tiles:
                    inference_image = resize_for_inference(
                        tile.image, int(maximum_dimension)
                    )
                    tile_answer, tile_stats = engine.ask(
                        inference_image,
                        prompt_plan.model_prompt,
                        [],
                        generation_mode=selected_mode,
                        max_new_tokens=int(max_new_tokens),
                        temperature=max(0.1, float(temperature)),
                    )
                    raw_answers.append(tile_answer)
                    if tile_stats:
                        runtime_values.append(tile_stats)
                    tile_detections = parse_detections(tile_answer, question)
                    detections.extend(
                        remap_detections(tile_detections, tile.bounds, image.size)
                    )
                detections = deduplicate_detections(detections)
                raw_answer = "\n".join(raw_answers)
                runtime_stats = runtime_values[-1] if runtime_values else ""
                inference_summary = f"{len(tiles)} high-detail tile(s)"
            else:
                inference_image = resize_for_inference(image, int(maximum_dimension))
                raw_answer, runtime_stats = engine.ask(
                    inference_image,
                    prompt_plan.model_prompt,
                    prior_turns,
                    generation_mode=selected_mode,
                    max_new_tokens=int(max_new_tokens),
                    temperature=float(temperature),
                )
                detections = parse_detections(raw_answer, question)
                inference_summary = (
                    f"{inference_image.width} × {inference_image.height} px"
                )
            display_answer = format_answer(raw_answer, detections, question)
            output_image = annotate_image(image, detections)
            chat.append({"role": "assistant", "content": display_answer})

            stored_turns = [
                {"question": turn.question, "raw_answer": turn.raw_answer}
                for turn in prior_turns
            ]
            stored_turns.append(
                {
                    "question": prompt_plan.model_prompt,
                    "raw_answer": display_answer if prompt_plan.spatial else raw_answer,
                }
            )
            new_state = {"turns": stored_turns}
            elapsed = time.perf_counter() - started
            status = (
                f"Ready · {engine.device.upper()} · {inference_summary} · "
                f"{selected_mode} · {len(detections)} location(s) · {elapsed:.1f}s"
            )
            if runtime_stats:
                status += f" · {html.escape(runtime_stats)}"
            return "", chat, output_image, new_state, status
        except Exception as exc:
            message = _friendly_error(exc)
            chat.append({"role": "assistant", "content": f"Inference failed: {message}"})
            return "", chat, image, state or _empty_state(), f"Error · {message}"

    def clear_conversation(image: Image.Image | None):
        return _initial_chat(image is not None), image, _empty_state(), "Conversation cleared."

    def unload_model():
        engine.unload()
        return "Model unloaded; GPU memory released. It will reload on the next question."

    with gr.Blocks(title=APP_NAME) as demo:
        gr.HTML(
            f"<div class='hero'><h1>{APP_NAME}</h1>"
            "<div class='hint'>One image · ongoing conversation · spatial answers drawn in place</div></div>"
        )

        session = gr.State(initial_state)
        shutdown_armed = gr.State(False)
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, min_width=460):
                image_input = gr.Image(
                    value=initial_image,
                    type="pil",
                    label="Source image",
                    sources=["upload", "clipboard"],
                    height=360,
                )
                result_image = gr.Image(
                    value=initial_image,
                    type="pil",
                    label="Latest spatial answer",
                    interactive=False,
                    height=430,
                )

            with gr.Column(scale=6, min_width=500):
                chatbot = gr.Chatbot(
                    value=_initial_chat(initial_image is not None),
                    label="Conversation",
                    height=610,
                    buttons=["copy", "copy_all"],
                )
                question = gr.Textbox(
                    label="Ask about this image",
                    placeholder="e.g. Locate every building beside the road",
                    lines=2,
                    elem_id="question",
                )
                with gr.Row():
                    send = gr.Button("Ask LocateAnything", variant="primary", scale=4)
                    clear = gr.Button("Clear conversation", scale=2)

                gr.Examples(
                    examples=[
                        ["Describe this image in one paragraph."],
                        ["Locate all buildings."],
                        ["Locate every visible vehicle."],
                        ["Point to the largest man-made structure."],
                        ["Describe the visible land cover."],
                    ],
                    inputs=question,
                    label="Prompt ideas",
                )

        status = gr.Markdown(
            "Image ready; model will load on the first question."
            if initial_image is not None
            else "No image loaded; model will load on the first question."
        )

        with gr.Accordion("Performance settings", open=False):
            with gr.Row():
                generation_mode = gr.Dropdown(
                    choices=["auto", "hybrid", "fast", "slow"],
                    value="auto",
                    label="Generation mode",
                    info="Auto uses Hybrid for locations and Slow for general chat.",
                )
                spatial_search = gr.Dropdown(
                    choices=["auto", "tiled", "whole"],
                    value="auto",
                    label="Spatial search",
                    info="Auto tiles large images to preserve small-object detail.",
                )
                maximum_dimension = gr.Dropdown(
                    choices=[512, 768, 1024, 1280, 1536],
                    value=768,
                    label="Image resolution (long edge)",
                    info="768 is the safe starting point for a 12 GB GPU.",
                )
                max_new_tokens = gr.Slider(
                    256,
                    4096,
                    value=2048,
                    step=256,
                    label="Maximum answer tokens",
                )
                temperature = gr.Slider(
                    0.1,
                    1.2,
                    value=0.7,
                    step=0.1,
                    label="Temperature",
                )
            with gr.Row():
                unload = gr.Button("Unload model / release GPU memory")
                shutdown = gr.Button("Shut down server", variant="stop")

        inputs = [
            question,
            image_input,
            chatbot,
            session,
            generation_mode,
            spatial_search,
            maximum_dimension,
            max_new_tokens,
            temperature,
        ]
        outputs = [question, chatbot, result_image, session, status]
        send.click(ask, inputs=inputs, outputs=outputs, show_progress="full")
        question.submit(ask, inputs=inputs, outputs=outputs, show_progress="full")
        image_input.change(
            _on_image_change,
            inputs=image_input,
            outputs=[result_image, chatbot, session, status],
        )
        clear.click(
            clear_conversation,
            inputs=image_input,
            outputs=[chatbot, result_image, session, status],
        )
        unload.click(unload_model, outputs=status)
        shutdown.click(
            shutdown_server,
            inputs=shutdown_armed,
            outputs=[shutdown_armed, status],
            queue=False,
            api_name="shutdown_server",
        )

    return demo


def load_initial_image(path: str | None) -> Image.Image | None:
    if not path:
        return None
    image_path = Path(path).expanduser().resolve()
    if image_path.is_dir():
        supported = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".pdf"}
        candidates = sorted(
            item for item in image_path.iterdir()
            if item.is_file() and item.suffix.lower() in supported
        )
        if not candidates:
            raise FileNotFoundError(f"No supported image or PDF found in: {image_path}")
        image_path = candidates[0]
    if not image_path.is_file():
        raise FileNotFoundError(f"Image does not exist: {image_path}")

    if image_path.suffix.lower() == ".pdf":
        import pypdfium2 as pdfium

        document = pdfium.PdfDocument(str(image_path))
        if len(document) == 0:
            document.close()
            raise ValueError(f"PDF has no pages: {image_path}")
        page = document[0]
        try:
            return normalise_image(page.render(scale=2).to_pil())
        finally:
            page.close()
            document.close()

    with Image.open(image_path) as image:
        return normalise_image(image)
