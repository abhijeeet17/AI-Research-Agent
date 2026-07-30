from typing import List, Dict, Any
from langchain_core.tools import tool
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


@tool("arxiv_search")
def arxiv_search(query: str) -> List[Dict[str, Any]]:
    """Search Arxiv for research papers and return title, url, abstract, and pdf url."""
    try:
        import arxiv
    except ImportError:
        logger.error("arxiv package is not installed")
        return []

    results: List[Dict[str, Any]] = []
    try:
        search = arxiv.Search(
            query=query,
            max_results=settings.max_search_results,
            sort_by=arxiv.SortCriterion.Relevance,
        )
        client = arxiv.Client()
        for entry in client.results(search):
            results.append({
                "title": entry.title,
                "url": entry.entry_id,
                "pdf_url": entry.pdf_url,
                "content": entry.summary,
                "score": 1.0,
                "source_type": "arxiv",
                "published": str(entry.published),
            })
    except Exception as exc:
        logger.error(f"Arxiv search failed: {exc}")

    return results
