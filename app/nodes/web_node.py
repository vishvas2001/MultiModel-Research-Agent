from app.tools.web_search import search_web


def web_node(state):
    return {"context": search_web(state["query"]), "source": "web"}
