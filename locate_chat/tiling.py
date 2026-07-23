"""High-detail tiled inference and coordinate remapping."""

from __future__ import annotations

from dataclasses import dataclass
import math

from PIL import Image

from .annotations import Detection


@dataclass(frozen=True, slots=True)
class ImageTile:
    image: Image.Image
    bounds: tuple[int, int, int, int]


def _choose_grid(
    width: int, height: int, maximum_dimension: int, max_tiles: int
) -> tuple[int, int]:
    candidates = [
        (columns, rows)
        for rows in range(1, max_tiles + 1)
        for columns in range(1, max_tiles + 1)
        if columns * rows <= max_tiles
    ]
    target = maximum_dimension * 1.35
    suitable = [
        grid
        for grid in candidates
        if max(width / grid[0], height / grid[1]) <= target
    ]
    if suitable:
        return min(
            suitable,
            key=lambda grid: (
                grid[0] * grid[1],
                max(width / grid[0], height / grid[1]),
            ),
        )
    return min(
        candidates,
        key=lambda grid: (
            max(width / grid[0], height / grid[1]),
            grid[0] * grid[1],
        ),
    )


def make_tiles(
    image: Image.Image,
    maximum_dimension: int,
    mode: str = "auto",
    *,
    max_tiles: int = 6,
    overlap: float = 0.08,
) -> list[ImageTile]:
    """Split a large image into at most ``max_tiles`` overlapping regions."""

    if mode not in {"auto", "tiled", "whole"}:
        raise ValueError("Spatial search must be auto, tiled, or whole.")
    maximum_dimension = max(256, int(maximum_dimension))
    max_tiles = max(1, int(max_tiles))
    width, height = image.size

    if mode == "whole" or (
        mode == "auto" and max(width, height) <= maximum_dimension * 1.35
    ):
        return [ImageTile(image.copy(), (0, 0, width, height))]

    columns, rows = _choose_grid(width, height, maximum_dimension, max_tiles)
    if mode == "tiled" and columns * rows == 1 and max_tiles >= 2:
        columns, rows = (2, 1) if width >= height else (1, 2)

    pad_x = round(width / columns * overlap / 2)
    pad_y = round(height / rows * overlap / 2)
    tiles: list[ImageTile] = []
    for row in range(rows):
        for column in range(columns):
            left = max(0, math.floor(column * width / columns) - pad_x)
            top = max(0, math.floor(row * height / rows) - pad_y)
            right = min(width, math.ceil((column + 1) * width / columns) + pad_x)
            bottom = min(height, math.ceil((row + 1) * height / rows) + pad_y)
            bounds = (left, top, right, bottom)
            tiles.append(ImageTile(image.crop(bounds), bounds))
    return tiles


def remap_detections(
    detections: list[Detection],
    tile_bounds: tuple[int, int, int, int],
    full_size: tuple[int, int],
) -> list[Detection]:
    """Map normalized tile coordinates into normalized full-image coordinates."""

    left, top, right, bottom = tile_bounds
    full_width, full_height = full_size
    tile_width, tile_height = right - left, bottom - top

    def map_x(value: float) -> float:
        return (left + value / 1000 * tile_width) / full_width * 1000

    def map_y(value: float) -> float:
        return (top + value / 1000 * tile_height) / full_height * 1000

    result: list[Detection] = []
    for detection in detections:
        if detection.kind == "box":
            x1, y1, x2, y2 = detection.coordinates
            coordinates = (map_x(x1), map_y(y1), map_x(x2), map_y(y2))
        else:
            x, y = detection.coordinates
            coordinates = (map_x(x), map_y(y))
        result.append(Detection(detection.kind, detection.label, coordinates))
    return result


def _box_iou(first: Detection, second: Detection) -> float:
    ax1, ay1, ax2, ay2 = first.coordinates
    bx1, by1, bx2, by2 = second.coordinates
    intersection = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(
        0.0, min(ay2, by2) - max(ay1, by1)
    )
    if not intersection:
        return 0.0
    first_area = (ax2 - ax1) * (ay2 - ay1)
    second_area = (bx2 - bx1) * (by2 - by1)
    return intersection / (first_area + second_area - intersection)


def deduplicate_detections(
    detections: list[Detection], box_iou_threshold: float = 0.45
) -> list[Detection]:
    """Remove duplicate predictions created by overlapping tiles."""

    unique: list[Detection] = []
    for detection in detections:
        duplicate = False
        for existing in unique:
            if detection.kind != existing.kind or detection.label != existing.label:
                continue
            if detection.kind == "box":
                duplicate = _box_iou(detection, existing) >= box_iou_threshold
            else:
                x, y = detection.coordinates
                other_x, other_y = existing.coordinates
                duplicate = math.hypot(x - other_x, y - other_y) <= 12
            if duplicate:
                break
        if not duplicate:
            unique.append(detection)
    return unique

