from PIL import Image

from locate_chat.annotations import (
    Detection,
    annotate_image,
    format_answer,
    parse_detections,
    resize_for_inference,
)


def test_parse_multiple_labels_boxes_and_point():
    answer = (
        "<ref>building</ref><box><100><200><300><400></box>"
        "<ref>vehicle</ref><box><900><800></box>"
    )

    result = parse_detections(answer, "locate things")

    assert result == [
        Detection("box", "building", (100.0, 200.0, 300.0, 400.0)),
        Detection("point", "vehicle", (900.0, 800.0)),
    ]


def test_parse_clamps_and_orders_box_coordinates():
    result = parse_detections(
        "<ref>road</ref><box><1100><900><-10><100></box>", "locate road"
    )
    assert result == [Detection("box", "road", (0.0, 100.0, 1000.0, 900.0))]


def test_annotation_keeps_original_dimensions_and_changes_pixels():
    image = Image.new("RGB", (200, 100), "white")
    result = annotate_image(image, [Detection("box", "shed", (100, 100, 800, 800))])
    assert result.size == image.size
    assert result.mode == "RGB"
    assert result.tobytes() != image.tobytes()


def test_resize_only_downscales():
    large = Image.new("RGB", (2000, 1000), "black")
    small = Image.new("RGB", (200, 100), "black")
    assert resize_for_inference(large, 1000).size == (1000, 500)
    assert resize_for_inference(small, 1000).size == (200, 100)


def test_human_readable_answer():
    detections = parse_detections(
        "<ref>tree</ref><box><1><2><3><4></box>", "Locate tree"
    )
    assert format_answer("<ref>tree</ref><box><1><2><3><4></box>", detections) == (
        "Located 1 box for tree. The result is drawn on the image."
    )


def test_none_box_never_leaks_model_tokens():
    raw = "<ref>where and what areuididings</ref><box>None</box><|im_end|>"
    answer = format_answer(raw, [], "Where and what are buildings?")
    assert "could not locate a reliable match" in answer
    assert "<ref>" not in answer
    assert "<box>" not in answer
    assert "<|im_end|>" not in answer


def test_tile_with_no_match_does_not_hide_other_tile_detections():
    raw = "<ref>building</ref><box>None</box><|im_end|>"
    detections = [Detection("box", "building", (1, 2, 3, 4))]
    assert format_answer(raw, detections) == (
        "Located 1 box for building. The result is drawn on the image."
    )


def test_box_plural_is_readable():
    detections = [
        Detection("box", "building", (1, 2, 3, 4)),
        Detection("box", "building", (5, 6, 7, 8)),
    ]
    assert format_answer("", detections).startswith("Located 2 boxes for building.")
