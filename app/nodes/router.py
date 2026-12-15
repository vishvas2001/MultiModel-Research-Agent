import os

from app.rag.retriever import get_vectorstore


def router_node(state):
    docs, scores = get_vectorstore().search(state["query"])
    threshold = float(os.getenv("PDF_DISTANCE_THRESHOLD", "1.0"))
    route = "pdf" if scores and scores[0] < threshold else "web"
    return {"route": route, "context": docs, "retrieved": docs}
