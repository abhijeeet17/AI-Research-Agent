from typing import List, Dict, Any
from langchain_core.tools import tool
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


@tool("wikipedia_search")
def wikipedia_search(query: str) -> List[Dict[str, Any]]:
    """Search Wikipedia and return a list of results with title, url, and summary content."""
    try:
        import wikipedia
    except ImportError:
        logger.error("wikipedia package is not installed")
        return []

    results: List[Dict[str, Any]] = []
    try:
        titles = wikipedia.search(query, results=settings.max_search_results)
    except Exception as exc:
        logger.error(f"Wikipedia search failed: {exc}")
        return []

    for title in titles:
        try:
            page = wikipedia.page(title, auto_suggest=False)
            results.append({
                "title": page.title,
                "url": page.url,
                "content": page.summary,
                "score": 1.0,
                "source_type": "wikipedia",
            })
        except Exception as exc:
            logger.warning(f"Skipping wikipedia page '{title}': {exc}")
            continue

    return results
