import json
from typing import Dict, Any
from langchain_core.messages import SystemMessage, HumanMessage
from config.llm_factory import get_llm
from prompts.templates import PLANNER_SYSTEM_PROMPT, PLANNER_USER_PROMPT
from utils.logger import get_logger

logger = get_logger(__name__)

ALLOWED_TOOLS = {"tavily", "wikipedia", "arxiv", "youtube", "calculator"}


def _parse_plan(raw_content: str) -> Dict[str, Any]:
    cleaned = raw_content.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.replace("json", "", 1).strip()
    return json.loads(cleaned)


def _fallback_plan(question: str) -> Dict[str, Any]:
    return {
        "sub_questions": [question],
        "tools_needed": ["tavily", "wikipedia"],
        "search_queries": [question],
    }


def run_planner(question: str) -> Dict[str, Any]:
    llm = get_llm()
    messages = [
        SystemMessage(content=PLANNER_SYSTEM_PROMPT),
        HumanMessage(content=PLANNER_USER_PROMPT.format(question=question)),
    ]

    try:
        response = llm.invoke(messages)
        plan = _parse_plan(response.content)
    except Exception as exc:
        logger.error(f"Planner failed, using fallback plan: {exc}")
        return _fallback_plan(question)

    tools_needed = [tool for tool in plan.get("tools_needed", []) if tool in ALLOWED_TOOLS]
    if not tools_needed:
        tools_needed = ["tavily", "wikipedia"]

    return {
        "sub_questions": plan.get("sub_questions") or [question],
        "tools_needed": tools_needed,
        "search_queries": plan.get("search_queries") or [question],
    }
