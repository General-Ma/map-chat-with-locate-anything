from PIL import Image

from locate_chat.annotations import Detection
from locate_chat.tiling import (
    deduplicate_detections,
    make_tiles,
    remap_detections,
)


def test_auto_tiles_high_resolution_image_without_exceeding_limit():
    image = Image.new("RGB", (2382, 1684))
    tiles = make_tiles(image, 768, "auto", max_tiles=6)
    assert len(tiles) == 6
    assert tiles[0].bounds[0:2] == (0, 0)
    assert tiles[-1].bounds[2:4] == image.size


def test_auto_keeps_small_image_whole():
    image = Image.new("RGB", (768, 500))
    tiles = make_tiles(image, 768, "auto")
    assert len(tiles) == 1
    assert tiles[0].bounds == (0, 0, 768, 500)


def test_tile_coordinates_remap_to_full_image():
    detection = Detection("box", "building", (0, 0, 1000, 1000))
    result = remap_detections([detection], (500, 250, 1000, 750), (2000, 1000))
    assert result == [Detection("box", "building", (250, 250, 500, 750))]


def test_overlapping_tile_predictions_are_deduplicated():
    detections = [
        Detection("box", "car", (100, 100, 200, 200)),
        Detection("box", "car", (105, 105, 202, 202)),
        Detection("box", "building", (105, 105, 202, 202)),
    ]
    assert deduplicate_detections(detections) == [detections[0], detections[2]]

