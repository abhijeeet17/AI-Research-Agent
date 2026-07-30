from typing import List
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.documents import Document
from config.llm_factory import get_llm
from prompts.templates import RESEARCHER_SYSTEM_PROMPT, RESEARCHER_USER_PROMPT
from utils.logger import get_logger

logger = get_logger(__name__)


def format_context_with_source_ids(documents: List[Document], source_id_by_url: dict) -> str:
    blocks = []
    for document in documents:
        url = document.metadata.get("source_url", "")
        source_id = source_id_by_url.get(url, "S0")
        title = document.metadata.get("title", "untitled")
        blocks.append(f"[{source_id}] {title}\n{document.page_content}")
    return "\n\n".join(blocks)


def run_researcher(sub_questions: List[str], context: str) -> str:
    llm = get_llm()
    messages = [
        SystemMessage(content=RESEARCHER_SYSTEM_PROMPT),
        HumanMessage(content=RESEARCHER_USER_PROMPT.format(
            sub_questions="\n".join(f"- {question}" for question in sub_questions),
            context=context,
        )),
    ]

    try:
        response = llm.invoke(messages)
        return response.content
    except Exception as exc:
        logger.error(f"Researcher agent failed: {exc}")
        return "Research notes could not be generated due to an internal error."
