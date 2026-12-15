import json

import pytest
from fastapi.testclient import TestClient

from api.main import app
from app.nodes.responder import ABSTAIN
from eval.offline import extract

client = TestClient(app)


def events(query):
    response = client.post("/api/chat/stream", json={"query": query})
    assert response.status_code == 200
    return [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ")
    ]


@pytest.fixture(autouse=True)
def providers(monkeypatch, index):
    monkeypatch.setattr("api.main.get_vectorstore", lambda: index)
    monkeypatch.setattr("app.nodes.router.get_vectorstore", lambda: index)
    monkeypatch.setattr("app.nodes.responder.generate", extract)
    monkeypatch.setattr("app.nodes.web_node.search_web", lambda q: [])
    monkeypatch.setenv("PDF_DISTANCE_THRESHOLD", "1")


def test_upload_then_query(page_bytes):
    events("warm up")
    data = page_bytes(1)
    for expected in ("indexed", "already_indexed"):
        res = client.post("/api/upload", files={"file": ("travel.pdf", data)})
        assert res.json()["status"] == expected
    stream = events("When do travel claims expire?")
    terminal = [e for e in stream if e["type"] != "log"]
    assert [e["type"] for e in terminal] == ["token", "done"]
    assert "14 days" in terminal[0]["content"]
    assert terminal[0]["citations"][0]["page"] == 1
    assert terminal[0]["citations"][0]["source"] == "travel.pdf"


def test_no_evidence_does_not_call_generator(monkeypatch):
    monkeypatch.setattr(
        "app.nodes.responder.generate", lambda *args: pytest.fail("called model")
    )
    stream = events("unknown")
    assert any(e.get("content") == "web" for e in stream)
    assert stream[-2] == {"type": "token", "content": ABSTAIN, "citations": []}


def test_provider_failure(monkeypatch):
    def failed(_):
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr("app.nodes.web_node.search_web", failed)
    stream = events("unknown")
    assert stream[-1]["type"] == "error"
    assert all(e["type"] != "done" for e in stream)


def test_invalid_citation_abstains(monkeypatch):
    doc = {
        "source": "https://example.org",
        "page": None,
        "title": "Example",
        "text": "Evidence.",
    }
    monkeypatch.setattr("app.nodes.web_node.search_web", lambda _: [doc])
    monkeypatch.setattr(
        "app.nodes.responder.generate", lambda *args: {"answer": "test", "sources": [2]}
    )
    assert events("query")[-2]["content"] == ABSTAIN


def test_invalid_requests():
    assert client.post("/api/chat/stream", json={"query": "  "}).status_code == 422
    assert (
        client.post("/api/upload", files={"file": ("invalid.pdf", b"bad")}).status_code
        == 422
    )
    assert (
        client.post("/api/upload", files={"file": ("invalid.txt", b"bad")}).status_code
        == 422
    )


@pytest.mark.parametrize(
    "name", ["../outside.pdf", r"..\outside.pdf", "drive:stream.pdf"]
)
def test_path_rejected(name, page_bytes):
    assert (
        client.post("/api/upload", files={"file": (name, page_bytes(1))}).status_code
        == 422
    )


def test_size_limit(monkeypatch):
    monkeypatch.setattr("api.main.MAX_UPLOAD", 3)
    assert (
        client.post("/api/upload", files={"file": ("big.pdf", b"1234")}).status_code
        == 413
    )


def test_upload_provider_error(index, page_bytes, monkeypatch):
    def unavailable(texts):
        raise ValueError("sensitive provider details")

    monkeypatch.setattr(index.embedder, "embed_documents", unavailable)
    response = client.post("/api/upload", files={"file": ("a.pdf", page_bytes(1))})
    assert response.status_code == 503
    assert "sensitive" not in response.text
    assert not index.path.exists()
