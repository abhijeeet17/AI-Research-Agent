import json
from typing import Dict, Any, List
from langchain_core.messages import SystemMessage, HumanMessage
from config.llm_factory import get_llm
from prompts.templates import FACT_CHECKER_SYSTEM_PROMPT, FACT_CHECKER_USER_PROMPT
from utils.logger import get_logger

logger = get_logger(__name__)


def _parse_fact_check(raw_content: str) -> Dict[str, Any]:
    cleaned = raw_content.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.strip("`")
        cleaned = cleaned.replace("json", "", 1).strip()
    return json.loads(cleaned)


def run_fact_checker(notes: str, sources: List[Dict[str, Any]]) -> Dict[str, Any]:
    llm = get_llm()
    trust_scores = "\n".join(
        f"{source['id']}: {source['title']} (trust_score={source.get('trust_score', 0.5)})"
        for source in sources
    )

    messages = [
        SystemMessage(content=FACT_CHECKER_SYSTEM_PROMPT),
        HumanMessage(content=FACT_CHECKER_USER_PROMPT.format(notes=notes, trust_scores=trust_scores)),
    ]

    try:
        response = llm.invoke(messages)
        result = _parse_fact_check(response.content)
    except Exception as exc:
        logger.error(f"Fact checker failed: {exc}")
        return {"verified_facts": [], "conflicts": [], "unverified_claims": []}

    return {
        "verified_facts": result.get("verified_facts", []),
        "conflicts": result.get("conflicts", []),
        "unverified_claims": result.get("unverified_claims", []),
    }
