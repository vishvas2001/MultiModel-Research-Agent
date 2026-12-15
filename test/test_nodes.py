from app.graph.builder import build_graph
from app.nodes.responder import ABSTAIN
from eval.offline import extract


def test_graph_finds_short_pdf_answer_after_empty_query(index, page_bytes, monkeypatch):
    monkeypatch.setattr("app.nodes.router.get_vectorstore", lambda: index)
    monkeypatch.setattr("app.nodes.web_node.search_web", lambda _: [])
    monkeypatch.setattr("app.nodes.responder.generate", extract)
    graph = build_graph()
    empty = graph.invoke({"query": "Unknown"})
    assert empty["source"] == "web" and empty["answer"] == ABSTAIN
    index.upload("policy.pdf", page_bytes(1))
    result = graph.invoke({"query": "travel claims expire"})
    assert result["source"] == "pdf" and "14 days" in result["answer"]
    assert result["citations"][0]["source"] == "policy.pdf"
