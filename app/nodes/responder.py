import json

from app.llm.model import get_model
from app.llm.prompts import build_prompt

ABSTAIN = "Insufficient evidence to answer."


def generate(query, context):
    raw = get_model().bind(format="json").invoke(build_prompt(query, context))
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return {}


def responder_node(state):
    context = state.get("context", [])
    result = generate(state["query"], context) if context else {}
    if isinstance(result, dict):
        ids = result.get("sources")
        answer = result.get("answer")
        if (
            isinstance(answer, str)
            and answer.strip()
            and answer.strip() != ABSTAIN
            and isinstance(ids, list)
            and ids
            and all(type(i) is int and 1 <= i <= len(context) for i in ids)
        ):
            return {
                "answer": answer.strip(),
                "citations": [context[i - 1] for i in dict.fromkeys(ids)],
            }
    return {"answer": ABSTAIN, "citations": []}
