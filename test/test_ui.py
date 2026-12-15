import json
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest


class ReplayResponse:
    def __init__(self, events):
        self.events = events

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def raise_for_status(self):
        pass

    def iter_lines(self):
        for event in self.events:
            yield b"data: " + json.dumps(event).encode()


@pytest.mark.parametrize(
    ("events", "expected"),
    [
        (
            [
                {"type": "token", "content": "14 days", "citations": []},
                {"type": "done"},
            ],
            "14 days",
        ),
        (
            [{"type": "error", "content": "Provider unavailable"}],
            "Request failed: Provider unavailable",
        ),
        ([], "Request failed: Connection closed before completion."),
    ],
)
def test_ui_terminal_state(monkeypatch, events, expected):
    monkeypatch.setattr("requests.post", lambda *a, **kw: ReplayResponse(events))
    app = AppTest.from_file(
        str(Path(__file__).resolve().parents[1] / "ui" / "app.py"), default_timeout=20
    ).run()
    app.chat_input[0].set_value("deadline").run()
    assert not app.exception
    assert app.session_state["messages"][-1]["content"] == expected
