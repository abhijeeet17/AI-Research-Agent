from typing import List, Dict, Any
from langchain_core.messages import SystemMessage, HumanMessage
from config.llm_factory import get_llm
from prompts.templates import SUMMARIZER_SYSTEM_PROMPT, SUMMARIZER_USER_PROMPT
from utils.logger import get_logger

logger = get_logger(__name__)


def run_summarizer(verified_facts: List[Dict[str, Any]], notes: str) -> str:
    llm = get_llm()
    facts_text = "\n".join(
        f"- {fact['statement']} ({', '.join(fact.get('source_ids', []))})"
        for fact in verified_facts
    )

    messages = [
        SystemMessage(content=SUMMARIZER_SYSTEM_PROMPT),
        HumanMessage(content=SUMMARIZER_USER_PROMPT.format(verified_facts=facts_text, notes=notes)),
    ]

    try:
        response = llm.invoke(messages)
        return response.content
    except Exception as exc:
        logger.error(f"Summarizer agent failed: {exc}")
        return "Summary could not be generated due to an internal error."
