from typing import List, Dict, Any
from langchain_core.documents import Document
from utils.helpers import clean_text
from utils.logger import get_logger

logger = get_logger(__name__)


def load_web_result(raw: Dict[str, Any]) -> Document:
    content = clean_text(raw.get("content", "") or raw.get("text", ""))
    metadata = {
        "source_url": raw.get("url", ""),
        "title": raw.get("title", raw.get("url", "untitled")),
        "document_type": raw.get("source_type", "web"),
        "page": raw.get("page", 0),
    }
    return Document(page_content=content, metadata=metadata)


def load_pdf_result(raw: Dict[str, Any], title: str = "") -> Document:
    content = clean_text(raw.get("text", ""))
    metadata = {
        "source_url": raw.get("source", ""),
        "title": title or raw.get("source", "pdf-document"),
        "document_type": "pdf",
        "page": 0,
        "num_pages": raw.get("num_pages", 0),
    }
    return Document(page_content=content, metadata=metadata)


def load_text_file(path: str) -> Document:
    with open(path, "r", encoding="utf-8", errors="ignore") as handle:
        content = clean_text(handle.read())
    document_type = "markdown" if path.endswith(".md") else "txt"
    metadata = {
        "source_url": path,
        "title": path.split("/")[-1],
        "document_type": document_type,
        "page": 0,
    }
    return Document(page_content=content, metadata=metadata)


def build_documents_from_search_results(results: List[Dict[str, Any]]) -> List[Document]:
    documents: List[Document] = []
    for item in results:
        if not item.get("content") and not item.get("text"):
            continue
        documents.append(load_web_result(item))
    return documents
