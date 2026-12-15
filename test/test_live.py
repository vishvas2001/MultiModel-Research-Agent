import os

import pytest

from app.graph.builder import build_graph
from app.rag.retriever import get_vectorstore
from eval.run import PDF


@pytest.mark.skipif(
    os.getenv("RUN_OLLAMA_SMOKE") != "1", reason="requires running Ollama models"
)
def test_live_ollama(tmp_path, monkeypatch):
    monkeypatch.setenv("RESEARCH_DATA", str(tmp_path))
    get_vectorstore.cache_clear()
    try:
        get_vectorstore().upload(PDF.name, PDF.read_bytes())
        result = build_graph().invoke(
            {"query": "After how many days do travel claims expire?"}
        )
        assert "14" in result["answer"]
        assert any(
            d["source"] == PDF.name and d["page"] == 1 for d in result["citations"]
        )
    finally:
        get_vectorstore.cache_clear()
