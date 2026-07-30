from typing import List, Dict, Any
from langchain_core.tools import tool
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


@tool("tavily_search")
def tavily_search(query: str) -> List[Dict[str, Any]]:
    """Search the web using Tavily and return a list of results with title, url, and content snippet."""
    try:
        from tavily import TavilyClient
    except ImportError:
        logger.error("tavily-python is not installed")
        return []

    if not settings.tavily_api_key:
        logger.warning("TAVILY_API_KEY is not set, skipping tavily search")
        return []

    client = TavilyClient(api_key=settings.tavily_api_key)
    try:
        response = client.search(
            query=query,
            max_results=settings.max_search_results,
            include_answer=False,
        )
    except Exception as exc:
        logger.error(f"Tavily search failed: {exc}")
        return []

    results = []
    for item in response.get("results", []):
        results.append({
            "title": item.get("title", ""),
            "url": item.get("url", ""),
            "content": item.get("content", ""),
            "score": item.get("score", 0.0),
            "source_type": "web",
        })
    return results
