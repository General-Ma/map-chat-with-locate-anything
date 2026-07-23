from locate_chat.inference import LocateAnythingEngine
from locate_chat.ui import APP_NAME, create_demo, schedule_server_shutdown


def test_demo_builds_with_current_gradio():
    demo = create_demo(LocateAnythingEngine("nvidia/LocateAnything-3B"))
    assert demo is not None
    assert demo.title == APP_NAME == "MapChatWithLocateAnything"


def test_graceful_shutdown_unloads_model_before_closing(monkeypatch):
    actions = []

    class FakeEngine:
        def unload(self):
            actions.append("unload")

    class FakeDemo:
        def close(self, verbose=True):
            actions.append(("close", verbose))

    class ImmediateTimer:
        def __init__(self, _delay, callback):
            self.callback = callback

        def start(self):
            self.callback()

    monkeypatch.setattr("locate_chat.ui.threading.Timer", ImmediateTimer)
    message = schedule_server_shutdown(FakeEngine(), FakeDemo())

    assert message.startswith("Shutting down server")
    assert actions == ["unload", ("close", False)]
