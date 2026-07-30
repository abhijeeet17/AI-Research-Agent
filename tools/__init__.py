from tools.tavily import tavily_search
from tools.wikipedia import wikipedia_search
from tools.arxiv import arxiv_search
from tools.youtube import youtube_search
from tools.calculator import calculator
from tools.pdf_loader import pdf_loader
from tools.url_loader import url_loader

ALL_TOOLS = [
    tavily_search,
    wikipedia_search,
    arxiv_search,
    youtube_search,
    calculator,
    pdf_loader,
    url_loader,
]

SEARCH_TOOLS = {
    "tavily": tavily_search,
    "wikipedia": wikipedia_search,
    "arxiv": arxiv_search,
    "youtube": youtube_search,
}

TOOL_REGISTRY = {t.name: t for t in ALL_TOOLS}

__all__ = [
    "tavily_search",
    "wikipedia_search",
    "arxiv_search",
    "youtube_search",
    "calculator",
    "pdf_loader",
    "url_loader",
    "ALL_TOOLS",
    "SEARCH_TOOLS",
    "TOOL_REGISTRY",
]
