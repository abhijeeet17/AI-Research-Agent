from typing import List, Dict, Any
from langchain_core.tools import tool
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


@tool("youtube_search")
def youtube_search(query: str) -> List[Dict[str, Any]]:
    """Search YouTube for videos related to the query and return title, url, and description."""
    if not settings.youtube_api_key:
        logger.warning("YOUTUBE_API_KEY is not set, skipping youtube search")
        return []

    try:
        from googleapiclient.discovery import build
    except ImportError:
        logger.error("google-api-python-client is not installed")
        return []

    results: List[Dict[str, Any]] = []
    try:
        youtube = build("youtube", "v3", developerKey=settings.youtube_api_key)
        response = youtube.search().list(
            q=query,
            part="snippet",
            type="video",
            maxResults=settings.max_search_results,
        ).execute()

        for item in response.get("items", []):
            video_id = item["id"]["videoId"]
            snippet = item["snippet"]
            results.append({
                "title": snippet.get("title", ""),
                "url": f"https://www.youtube.com/watch?v={video_id}",
                "content": snippet.get("description", ""),
                "score": 1.0,
                "source_type": "youtube",
            })
    except Exception as exc:
        logger.error(f"YouTube search failed: {exc}")

    return results
