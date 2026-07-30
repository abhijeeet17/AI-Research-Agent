from typing import Dict, Any
from langchain_core.tools import tool
from utils.logger import get_logger
from utils.helpers import clean_text

logger = get_logger(__name__)


@tool("url_loader")
def url_loader(url: str) -> Dict[str, Any]:
    """Fetch a web page and return the cleaned visible text content."""
    try:
        import requests
        from bs4 import BeautifulSoup
    except ImportError:
        logger.error("requests or beautifulsoup4 is not installed")
        return {"text": "", "url": url}

    try:
        response = requests.get(url, timeout=20, headers={"User-Agent": "ResearchAgent/1.0"})
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "html.parser")

        for tag in soup(["script", "style", "nav", "footer", "header"]):
            tag.decompose()

        text = clean_text(soup.get_text(separator=" "))
        return {"text": text, "url": url}
    except Exception as exc:
        logger.error(f"Failed to load URL {url}: {exc}")
        return {"text": "", "url": url}
