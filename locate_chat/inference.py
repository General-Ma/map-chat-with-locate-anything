"""A lazy, stateful wrapper around NVIDIA LocateAnything."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import os
import threading
from typing import Any

from PIL import Image


@dataclass(frozen=True, slots=True)
class Turn:
    question: str
    raw_answer: str


class LocateAnythingEngine:
    """Load the large model once and serialize GPU inference calls."""

    def __init__(self, model_id: str, device: str = "auto") -> None:
        self.model_id = model_id
        self.requested_device = device
        self.model: Any | None = None
        self.processor: Any | None = None
        self.tokenizer: Any | None = None
        self.device = "unloaded"
        self.dtype: Any | None = None
        self._lock = threading.RLock()

    @property
    def loaded(self) -> bool:
        return self.model is not None

    def _resolve_device(self, torch: Any) -> str:
        requested = self.requested_device.lower()
        if requested == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        if requested == "cuda" and not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested but PyTorch cannot access the GPU. "
                "Run the CUDA check in README.md."
            )
        if requested not in {"cuda", "cpu"}:
            raise ValueError("Device must be auto, cuda, or cpu.")
        return requested

    def load(self) -> None:
        with self._lock:
            if self.loaded:
                return

            try:
                import torch
                from transformers import AutoModel, AutoProcessor, AutoTokenizer
            except ImportError as exc:
                raise RuntimeError(
                    "Model dependencies are missing. Run setup.ps1 (Windows) or "
                    "install requirements.txt."
                ) from exc

            self.device = self._resolve_device(torch)
            self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
            token = os.getenv("HF_TOKEN") or None

            if self.device == "cuda":
                torch.backends.cuda.matmul.allow_tf32 = True

            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_id, trust_remote_code=True, token=token
                )
                self.processor = AutoProcessor.from_pretrained(
                    self.model_id, trust_remote_code=True, token=token
                )
                self.model = AutoModel.from_pretrained(
                    self.model_id,
                    torch_dtype=self.dtype,
                    trust_remote_code=True,
                    token=token,
                    low_cpu_mem_usage=True,
                    _attn_implementation="sdpa",
                ).to(self.device).eval()
            except Exception:
                self.model = self.processor = self.tokenizer = None
                self.device = "unloaded"
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise

    @staticmethod
    def build_messages(
        image: Image.Image,
        question: str,
        prior_turns: list[Turn],
        history_limit: int = 6,
    ) -> list[dict[str, Any]]:
        """Build a multi-turn chat with the image attached exactly once."""

        kept_turns = prior_turns[-max(0, history_limit) :] if history_limit else []
        messages: list[dict[str, Any]] = []

        if kept_turns:
            first = kept_turns[0]
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": first.question},
                    ],
                }
            )
            messages.append({"role": "assistant", "content": first.raw_answer})
            for turn in kept_turns[1:]:
                messages.append(
                    {
                        "role": "user",
                        "content": [{"type": "text", "text": turn.question}],
                    }
                )
                messages.append({"role": "assistant", "content": turn.raw_answer})
            messages.append(
                {"role": "user", "content": [{"type": "text", "text": question}]}
            )
        else:
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": question},
                    ],
                }
            )

        return messages

    def ask(
        self,
        image: Image.Image,
        question: str,
        prior_turns: list[Turn],
        *,
        generation_mode: str = "hybrid",
        max_new_tokens: int = 2048,
        temperature: float = 0.7,
    ) -> tuple[str, str]:
        """Return ``(raw_answer, runtime_stats)`` for one conversational turn."""

        with self._lock:
            self.load()
            import torch

            messages = self.build_messages(image, question, prior_turns)
            text = self.processor.py_apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            images, videos = self.processor.process_vision_info(messages)
            inputs = self.processor(
                text=[text], images=images, videos=videos, return_tensors="pt"
            )

            try:
                inputs = inputs.to(self.device)
                with torch.inference_mode():
                    response = self.model.generate(
                        pixel_values=inputs["pixel_values"].to(self.dtype),
                        input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        image_grid_hws=inputs.get("image_grid_hws"),
                        tokenizer=self.tokenizer,
                        max_new_tokens=int(max_new_tokens),
                        use_cache=True,
                        generation_mode=generation_mode,
                        temperature=float(temperature),
                        do_sample=temperature > 0,
                        top_p=0.9,
                        top_k=50,
                        repetition_penalty=1.1,
                        verbose=False,
                    )
            except torch.OutOfMemoryError as exc:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                raise RuntimeError(
                    "The GPU ran out of memory. Lower Image resolution and maximum "
                    "answer tokens, close other GPU applications, then retry."
                ) from exc

            stats = ""
            answer: Any = response
            if isinstance(response, tuple):
                answer = response[0]
                if len(response) >= 3:
                    stats = str(response[2] or "")
            if isinstance(answer, (list, tuple)) and answer:
                answer = answer[0]
            return str(answer).strip(), stats

    def unload(self) -> None:
        with self._lock:
            self.model = self.processor = self.tokenizer = None
            self.device = "unloaded"
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except ImportError:
                pass
