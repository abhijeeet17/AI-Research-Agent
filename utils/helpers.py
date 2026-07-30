import hashlib
import re
from typing import Iterable, List, TypeVar
from urllib.parse import urlparse, urlunparse

T = TypeVar("T")


def normalize_url(url: str) -> str:
    parsed = urlparse(url.strip())
    normalized = parsed._replace(fragment="", query=parsed.query)
    return urlunparse(normalized).rstrip("/")


def deduplicate_by_key(items: Iterable[T], key_fn) -> List[T]:
    seen = set()
    result: List[T] = []
    for item in items:
        key = key_fn(item)
        if key not in seen:
            seen.add(key)
            result.append(item)
    return result


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def clean_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"[^\S\r\n]{2,}", " ", text)
    return text.strip()


def truncate(text: str, max_chars: int) -> str:
    return text if len(text) <= max_chars else text[:max_chars] + "..."


def safe_int(value, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default
