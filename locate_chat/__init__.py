"""Local conversational UI for NVIDIA LocateAnything."""

from .cache import configure_project_cache

configure_project_cache()

from .annotations import Detection, annotate_image, format_answer, parse_detections

__all__ = [
    "Detection",
    "annotate_image",
    "configure_project_cache",
    "format_answer",
    "parse_detections",
]
