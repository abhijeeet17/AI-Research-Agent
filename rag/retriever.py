from typing import List, Tuple
from langchain_core.documents import Document
from langchain_chroma import Chroma
from config.settings import settings
from utils.logger import get_logger

logger = get_logger(__name__)


def similarity_search(vectorstore: Chroma, query: str, k: int = None) -> List[Tuple[Document, float]]:
    k = k or settings.retrieval_top_k
    try:
        return vectorstore.similarity_search_with_relevance_scores(query, k=k)
    except Exception as exc:
        logger.error(f"Similarity search failed: {exc}")
        return []


def keyword_overlap_score(query: str, text: str) -> float:
    query_terms = set(query.lower().split())
    if not query_terms:
        return 0.0
    text_terms = set(text.lower().split())
    overlap = query_terms & text_terms
    return len(overlap) / len(query_terms)


def hybrid_search(vectorstore: Chroma, query: str, k: int = None) -> List[Tuple[Document, float]]:
    k = k or settings.retrieval_top_k
    semantic_results = similarity_search(vectorstore, query, k=k * 2)

    scored: List[Tuple[Document, float]] = []
    for document, semantic_score in semantic_results:
        keyword_score = keyword_overlap_score(query, document.page_content)
        final_score = 0.75 * semantic_score + 0.25 * keyword_score
        scored.append((document, final_score))

    scored.sort(key=lambda pair: pair[1], reverse=True)
    return scored[:k]


def multi_query_retrieve(vectorstore: Chroma, queries: List[str], k: int = None) -> List[Document]:
    k = k or settings.retrieval_top_k
    seen_hashes = set()
    combined: List[Document] = []

    for query in queries:
        for document, score in hybrid_search(vectorstore, query, k=k):
            content_hash = hash(document.page_content)
            if content_hash in seen_hashes:
                continue
            seen_hashes.add(content_hash)
            document.metadata["retrieval_score"] = score
            combined.append(document)

    combined.sort(key=lambda doc: doc.metadata.get("retrieval_score", 0.0), reverse=True)
    return combined[: k * 2]
