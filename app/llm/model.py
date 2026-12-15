import os
from functools import lru_cache


@lru_cache
def get_model():
    from langchain_ollama import OllamaLLM

    return OllamaLLM(
        model=os.getenv("ANSWER_MODEL", "qwen3:1.7b"),
        temperature=0,
        reasoning=False,
        client_kwargs={"timeout": 120},
    )
