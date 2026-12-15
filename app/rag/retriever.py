import os
from functools import lru_cache
from pathlib import Path

from app.rag.vectorstore import Index


@lru_cache
def get_vectorstore():
    model = os.getenv("EMBED_MODEL", "qwen3-embedding:8b")
    root = os.getenv("RESEARCH_DATA", Path(__file__).resolve().parents[2] / "data")
    if model == "hashing-4096":
        from app.rag.lexical import LexicalEncoder

        encoder = LexicalEncoder()
    else:
        from langchain_ollama import OllamaEmbeddings

        encoder = OllamaEmbeddings(model=model, client_kwargs={"timeout": 120})
    return Index(root, encoder, model)
