from typing import List, Dict, Any
from langchain_core.messages import SystemMessage, HumanMessage
from config.llm_factory import get_llm
from prompts.templates import REPORT_GENERATOR_SYSTEM_PROMPT, REPORT_GENERATOR_USER_PROMPT
from utils.logger import get_logger

logger = get_logger(__name__)


def _format_sources(sources: List[Dict[str, Any]]) -> str:
    lines = []
    for source in sources:
        lines.append(f"{source['id']}: {source['title']} | {source['url']} | type={source.get('document_type', 'web')}")
    return "\n".join(lines)


def run_report_generator(
    question: str,
    summary: str,
    verified_facts: List[Dict[str, Any]],
    conflicts: List[str],
    unverified_claims: List[str],
    sources: List[Dict[str, Any]],
) -> str:
    llm = get_llm()

    facts_text = "\n".join(
        f"- {fact['statement']} ({', '.join(fact.get('source_ids', []))}, confidence={fact.get('confidence', 'medium')})"
        for fact in verified_facts
    )
    conflicts_text = "\n".join(f"- {item}" for item in conflicts + unverified_claims) or "None identified."

    messages = [
        SystemMessage(content=REPORT_GENERATOR_SYSTEM_PROMPT),
        HumanMessage(content=REPORT_GENERATOR_USER_PROMPT.format(
            question=question,
            summary=summary,
            verified_facts=facts_text,
            conflicts=conflicts_text,
            sources=_format_sources(sources),
        )),
    ]

    try:
        response = llm.invoke(messages)
        return response.content
    except Exception as exc:
        logger.error(f"Report generator failed: {exc}")
        return f"# Report generation failed\n\nAn internal error occurred: {exc}"
