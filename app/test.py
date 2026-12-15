"""Manual smoke test using the configured providers."""

from app.graph.builder import build_graph

if __name__ == "__main__":
    result = build_graph().invoke({"query": "What is a black hole?"})
    print(result["answer"], result["citations"])
