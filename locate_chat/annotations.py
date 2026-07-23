"""Parse LocateAnything spatial tokens and render them on an image."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from typing import Iterable, Literal

from PIL import Image, ImageDraw, ImageFont, ImageOps


_TOKEN_PATTERN = re.compile(
    r"<(ref|box|point)>\s*(.*?)\s*</\1>", re.IGNORECASE | re.DOTALL
)
_NUMBER_PATTERN = re.compile(r"<\s*(-?\d+(?:\.\d+)?)\s*>")
_NO_RESULT_PATTERN = re.compile(
    r"<(?:box|point)>\s*(?:none|null|nil|n/?a|not\s+found)\s*</(?:box|point)>",
    re.IGNORECASE,
)
_CONTROL_PATTERN = re.compile(r"<\|[^>]+\|>")


@dataclass(frozen=True, slots=True)
class Detection:
    """One normalized model prediction, in LocateAnything's 0-1000 space."""

    kind: Literal["box", "point"]
    label: str
    coordinates: tuple[float, ...]

    def pixel_coordinates(self, width: int, height: int) -> tuple[float, ...]:
        if self.kind == "box":
            x1, y1, x2, y2 = self.coordinates
            return (
                x1 / 1000 * width,
                y1 / 1000 * height,
                x2 / 1000 * width,
                y2 / 1000 * height,
            )
        x, y = self.coordinates
        return (x / 1000 * width, y / 1000 * height)


def _clean_label(value: str) -> str:
    value = re.sub(r"<[^>]+>", "", value)
    return re.sub(r"\s+", " ", value).strip(" \n\t:,-") or "object"


def _fallback_label(question: str) -> str:
    # A short fallback is preferable to printing a whole instruction on the image.
    cleaned = re.sub(
        r"^(please\s+)?(locate|find|detect|point\s+to|show|identify)\s+",
        "",
        question.strip(),
        flags=re.IGNORECASE,
    )
    cleaned = cleaned.rstrip(".?! ")
    return cleaned[:60] or "object"


def parse_detections(answer: str, question: str = "") -> list[Detection]:
    """Parse boxes/points while preserving the most recent ``<ref>`` label.

    Current LocateAnything outputs points either as a two-coordinate ``<box>``
    token or as ``<point>``. Supporting both keeps this tolerant of model-code
    revisions and different generation modes.
    """

    detections: list[Detection] = []
    current_label = _fallback_label(question)

    for match in _TOKEN_PATTERN.finditer(answer or ""):
        token_type, content = match.groups()
        token_type = token_type.lower()
        if token_type == "ref":
            current_label = _clean_label(content)
            continue

        values = tuple(float(value) for value in _NUMBER_PATTERN.findall(content))
        values = tuple(min(1000.0, max(0.0, value)) for value in values)
        if token_type == "point" and len(values) >= 2:
            detections.append(Detection("point", current_label, values[:2]))
        elif token_type == "box" and len(values) == 2:
            detections.append(Detection("point", current_label, values))
        elif token_type == "box" and len(values) >= 4:
            x1, y1, x2, y2 = values[:4]
            if x1 > x2:
                x1, x2 = x2, x1
            if y1 > y2:
                y1, y2 = y2, y1
            if x2 > x1 and y2 > y1:
                detections.append(Detection("box", current_label, (x1, y1, x2, y2)))

    return detections


def _colour_for(label: str) -> tuple[int, int, int]:
    palette = (
        (118, 185, 0),
        (0, 163, 224),
        (255, 132, 0),
        (214, 51, 132),
        (117, 76, 219),
        (0, 166, 118),
    )
    digest = hashlib.blake2b(label.encode("utf-8"), digest_size=2).digest()
    return palette[int.from_bytes(digest, "big") % len(palette)]


def _load_font(size: int) -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    for name in ("arial.ttf", "DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            pass
    return ImageFont.load_default()


def normalise_image(image: Image.Image) -> Image.Image:
    """Apply camera orientation and convert arbitrary uploads to RGB."""

    return ImageOps.exif_transpose(image).convert("RGB")


def resize_for_inference(image: Image.Image, maximum_dimension: int) -> Image.Image:
    """Downscale only; never enlarge an image or mutate the caller's copy."""

    image = normalise_image(image)
    maximum_dimension = max(256, int(maximum_dimension))
    if max(image.size) <= maximum_dimension:
        return image.copy()
    scale = maximum_dimension / max(image.size)
    size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
    return image.resize(size, Image.Resampling.LANCZOS)


def annotate_image(image: Image.Image, detections: Iterable[Detection]) -> Image.Image:
    """Return a fresh RGB image containing translucent boxes and labelled points."""

    base = normalise_image(image)
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    line_width = max(3, round(max(base.size) / 400))
    font = _load_font(max(14, round(max(base.size) / 80)))

    for detection in detections:
        colour = _colour_for(detection.label)
        pixel = detection.pixel_coordinates(*base.size)
        if detection.kind == "box":
            x1, y1, x2, y2 = pixel
            draw.rectangle(
                (x1, y1, x2, y2),
                fill=(*colour, 45),
                outline=(*colour, 255),
                width=line_width,
            )
            anchor_x, anchor_y = x1, y1
        else:
            anchor_x, anchor_y = pixel
            radius = max(7, line_width * 3)
            draw.ellipse(
                (
                    anchor_x - radius,
                    anchor_y - radius,
                    anchor_x + radius,
                    anchor_y + radius,
                ),
                fill=(*colour, 230),
                outline=(255, 255, 255, 255),
                width=max(2, line_width // 2),
            )

        label = detection.label[:80]
        left, top, right, bottom = draw.textbbox((0, 0), label, font=font)
        label_width, label_height = right - left + 12, bottom - top + 8
        label_y = anchor_y - label_height - line_width
        if label_y < 0:
            label_y = min(base.height - label_height, anchor_y + line_width)
        label_x = min(max(0, anchor_x), max(0, base.width - label_width))
        draw.rounded_rectangle(
            (label_x, label_y, label_x + label_width, label_y + label_height),
            radius=4,
            fill=(*colour, 245),
        )
        draw.text((label_x + 6, label_y + 3), label, fill="white", font=font)

    return Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")


def format_answer(
    answer: str, detections: list[Detection], question: str = ""
) -> str:
    """Convert the model's spatial markup into readable chat text."""

    answer = (answer or "").strip()
    explicit_no_result = bool(_NO_RESULT_PATTERN.search(answer))
    plain = _TOKEN_PATTERN.sub("", answer)
    plain = _CONTROL_PATTERN.sub("", plain)
    plain = re.sub(r"</?[^>]+>", "", plain)
    plain = re.sub(r"\s+", " ", plain).strip(" \n\t:,-")

    if detections:
        counts: dict[tuple[str, str], int] = {}
        for detection in detections:
            key = (detection.label, detection.kind)
            counts[key] = counts.get(key, 0) + 1
        summary = ", ".join(
            f"{count} "
            f"{kind if count == 1 else ('boxes' if kind == 'box' else 'points')} "
            f"for {label}"
            for (label, kind), count in counts.items()
        )
        prefix = f"{plain}\n\n" if plain else ""
        return f"{prefix}Located {summary}. The result is drawn on the image."

    if explicit_no_result or answer.lower().strip(" .") in {
        "none",
        "no",
        "null",
        "not found",
    }:
        target = question.strip().rstrip(".?! ")
        subject = f" for **{target}**" if target else ""
        return (
            f"I could not locate a reliable match{subject} in this image. "
            "Try a shorter prompt such as **Locate all buildings.**"
        )

    if plain and plain.lower() not in {"none", "null", "not found"}:
        return plain
    return (
        "I could not produce a reliable answer. Try a short, visible target such as "
        "**Locate all buildings.**"
    )
