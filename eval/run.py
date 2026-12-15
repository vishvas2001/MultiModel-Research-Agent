"""Run the application graph against a fixed PDF and frozen web corpus."""

import argparse
import json
import os
import re
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

from app.graph.builder import build_graph
from app.nodes.responder import ABSTAIN
from app.rag.vectorstore import Index
from eval.offline import LexicalEncoder, MiniLMEncoder, extract, replay_search

ROOT = Path(__file__).resolve().parent
PDF = ROOT / "demo-policy.pdf"


def normalized(text):
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def evaluate(mode):
    cases = json.loads((ROOT / "cases.json").read_text())
    corpus = json.loads((ROOT / "web.json").read_text())
    model = os.getenv("EMBED_MODEL", "qwen3-embedding:8b")
    if mode == "ollama":
        from app.rag.retriever import get_vectorstore

        encoder = get_vectorstore().embedder
    elif mode == "minilm":
        model, encoder = "sentence-transformers/all-MiniLM-L6-v2", MiniLMEncoder()
    else:
        model, encoder = "hashing-4096", LexicalEncoder()
    rows = []
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        index = Index(tmp, encoder, model)
        index.upload(PDF.name, PDF.read_bytes())
        stack.enter_context(
            patch("app.nodes.router.get_vectorstore", return_value=index)
        )
        stack.enter_context(
            patch(
                "app.nodes.web_node.search_web",
                side_effect=lambda q: replay_search(q, corpus),
            )
        )
        if mode != "ollama":
            stack.enter_context(
                patch("app.nodes.responder.generate", side_effect=extract)
            )
        graph = build_graph()
        for case in cases:
            start = perf_counter()
            state = graph.invoke({"query": case["question"]})
            source = case["source"]
            page = case["page"]

            def supports(doc, source=source, page=page):
                return doc["source"] == source and doc["page"] == page

            fact = normalized(case["fact"])
            answer_ok = bool(fact) and f" {fact} " in f" {normalized(state['answer'])} "
            citation_ok = any(
                supports(d) and f" {fact} " in f" {normalized(d['text'])} "
                for d in state["citations"]
            )
            rows.append(
                dict(
                    **case,
                    latency_ms=round((perf_counter() - start) * 1000, 2),
                    answer_ok=answer_ok if source else None,
                    citation_ok=citation_ok if source else None,
                    route=state["route"],
                    final_source=state["source"],
                    answer=state["answer"],
                    citations=state["citations"],
                    routing=state["route"] == case["expected_route"]
                    if source
                    else None,
                    hit3=any(map(supports, state["retrieved"]))
                    if case["page"]
                    else None,
                    grounded=answer_ok and citation_ok if source else None,
                    abstained=state["answer"] == ABSTAIN and not state["citations"]
                    if not source
                    else None,
                )
            )
    metrics = {}
    for key in ("routing", "hit3", "answer_ok", "citation_ok", "grounded", "abstained"):
        values = [r[key] for r in rows if r[key] is not None]
        metrics[key] = [sum(values), len(values)]
    return {
        "mode": mode,
        "embedding": model,
        "answer_model": os.getenv("ANSWER_MODEL", "qwen3:1.7b")
        if mode == "ollama"
        else "lexical sentence extraction",
        "threshold": float(os.getenv("PDF_DISTANCE_THRESHOLD", "1.0")),
        "metrics": metrics,
        "cases": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["offline", "minilm", "ollama"], default="offline"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = evaluate(args.mode)
    if args.output:
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["metrics"], indent=2))
