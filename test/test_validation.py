import json
from io import BytesIO
from unittest.mock import Mock

import pytest
from pypdf import PdfWriter

from app.nodes.responder import ABSTAIN, responder_node
from app.nodes.router import router_node
from app.rag.ingest import pdf_chunks
from eval.run import PDF


def test_page_boundaries_and_overlap(monkeypatch):
    text = "0123456789" * 101
    monkeypatch.setattr("pypdf.PageObject.extract_text", lambda page: text)
    chunks = pdf_chunks(PDF.read_bytes(), "source.pdf")
    assert [c["text"] for c in chunks[:3]] == [text[:500], text[450:950], text[900:]]
    assert [c["page"] for c in chunks[:4]] == [1, 1, 1, 2]


def test_blank_pdf():
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    stream = BytesIO()
    writer.write(stream)
    with pytest.raises(ValueError, match="no extractable"):
        pdf_chunks(stream.getvalue(), "blank.pdf")


@pytest.mark.parametrize("vector", [[float("nan")] * 4096, [1.0], []])
def test_bad_query_embedding(index, page_bytes, monkeypatch, vector):
    index.upload("a.pdf", page_bytes(1))
    monkeypatch.setattr(index.embedder, "embed_query", lambda q: vector)
    with pytest.raises(RuntimeError, match="Invalid embedding"):
        index.search("query")


def test_deleted_snapshot_clears_memory(index, page_bytes):
    index.upload("a.pdf", page_bytes(1))
    index.path.unlink()
    assert index.search("travel") == ([], [])


@pytest.mark.parametrize("distance,route", [(0.99, "pdf"), (1.0, "web"), (1.1, "web")])
def test_threshold(monkeypatch, distance, route):
    store = Mock()
    store.search.return_value = ([{"text": "evidence"}], [distance])
    monkeypatch.setattr("app.nodes.router.get_vectorstore", lambda: store)
    monkeypatch.setenv("PDF_DISTANCE_THRESHOLD", "1")
    assert router_node({"query": "test"})["route"] == route


@pytest.mark.parametrize(
    "raw",
    [
        "bad json",
        "null",
        '{"answer":"x","sources":[true]}',
        '{"answer":"x","sources":[1,0]}',
        json.dumps({"answer": ABSTAIN, "sources": [1]}),
    ],
)
def test_invalid_generation(monkeypatch, raw):
    model = Mock()
    model.bind.return_value.invoke.return_value = raw
    monkeypatch.setattr("app.nodes.responder.get_model", lambda: model)
    result = responder_node({"query": "why", "context": [{"text": "some evidence"}]})
    assert result == {"answer": ABSTAIN, "citations": []}


def test_citation_order_and_prompt(monkeypatch):
    model = Mock()
    model.bind.return_value.invoke.return_value = '{"answer":"fact","sources":[2,1,2]}'
    monkeypatch.setattr("app.nodes.responder.get_model", lambda: model)
    docs = [{"text": "first"}, {"text": "second"}]
    result = responder_node({"query": "why", "context": docs})
    prompt = model.bind.return_value.invoke.call_args.args[0]
    assert json.loads(prompt.splitlines()[-1])["evidence"][1] == {
        "id": 2,
        "text": "second",
    }
    assert result == {"answer": "fact", "citations": docs[::-1]}
