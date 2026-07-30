from typing import Literal
from graph.state import GraphState
from config.settings import settings


def route_after_rag(state: GraphState) -> Literal["retry_search", "research"]:
    context = state.get("retrieved_context", "")
    retry_count = state.get("retry_count", 0)

    if not context.strip() and retry_count < settings.max_retries:
        return "retry_search"
    return "research"


def route_after_fact_checker(state: GraphState) -> Literal["summarize", "research"]:
    verified_facts = state.get("verified_facts", [])
    retry_count = state.get("retry_count", 0)

    if not verified_facts and retry_count < settings.max_retries:
        return "research"
    return "summarize"
