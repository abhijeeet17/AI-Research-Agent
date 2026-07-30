import uuid
from typing import List, Optional
from langchain_core.documents import Document
from langchain_chroma import Chroma
from config.settings import settings
from rag.embeddings import get_embedding_model
from utils.logger import get_logger

logger = get_logger(__name__)

_vectorstore_cache: Optional[Chroma] = None


def get_vectorstore(collection_name: Optional[str] = None, fresh: bool = False) -> Chroma:
    global _vectorstore_cache
    if _vectorstore_cache is not None and not fresh:
        return _vectorstore_cache

    collection_name = collection_name or f"{settings.chroma_collection_name}_{uuid.uuid4().hex[:8]}"
    _vectorstore_cache = Chroma(
        collection_name=collection_name,
        embedding_function=get_embedding_model(),
        persist_directory=settings.chroma_persist_dir,
    )
    return _vectorstore_cache


def add_documents(documents: List[Document], vectorstore: Optional[Chroma] = None) -> List[str]:
    if not documents:
        return []
    store = vectorstore or get_vectorstore()
    ids = [str(uuid.uuid4()) for _ in documents]
    try:
        store.add_documents(documents=documents, ids=ids)
    except Exception as exc:
        logger.error(f"Failed to add documents to vectorstore: {exc}")
        return []
    return ids


def reset_vectorstore() -> None:
    global _vectorstore_cache
    _vectorstore_cache = None
