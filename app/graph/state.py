from typing import TypedDict


class Evidence(TypedDict):
    text: str
    source: str
    page: int | None
    title: str


class AgentState(TypedDict, total=False):
    query: str
    context: list[Evidence]
    route: str
    source: str
    retry: bool
    answer: str
    citations: list[Evidence]
    retrieved: list[Evidence]
