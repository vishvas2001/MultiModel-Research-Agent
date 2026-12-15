def critic_node(state):
    """Reject empty evidence. Relevance routing uses the retrieval distance."""
    return {"retry": not any(doc["text"].strip() for doc in state["context"])}
