from PIL import Image

from locate_chat.inference import LocateAnythingEngine, Turn


def test_first_message_contains_image():
    image = Image.new("RGB", (4, 4))
    messages = LocateAnythingEngine.build_messages(image, "What is here?", [])
    assert len(messages) == 1
    assert messages[0]["content"][0] == {"type": "image", "image": image}


def test_follow_up_preserves_recent_conversation_and_single_image():
    image = Image.new("RGB", (4, 4))
    turns = [Turn(f"q{i}", f"a{i}") for i in range(8)]
    messages = LocateAnythingEngine.build_messages(
        image, "follow up", turns, history_limit=2
    )
    assert messages[0]["content"][1]["text"] == "q6"
    assert messages[-1]["content"][0]["text"] == "follow up"
    assert sum(
        item.get("type") == "image"
        for message in messages
        if isinstance(message["content"], list)
        for item in message["content"]
    ) == 1
