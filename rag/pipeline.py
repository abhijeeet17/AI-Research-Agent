from typing import List, Dict, Any
from langchain_core.documents import Document
from rag.loader import build_documents_from_search_results, load_pdf_result
from rag.chunker import chunk_documents
from rag.vectorstore import get_vectorstore, add_documents, reset_vectorstore
from rag.retriever import multi_query_retrieve
from utils.logger import get_logger

logger = get_logger(__name__)


class RAGPipeline:
    def __init__(self, fresh_collection: bool = True):
        if fresh_collection:
            reset_vectorstore()
        self.vectorstore = get_vectorstore(fresh=fresh_collection)

    def ingest_search_results(self, search_results: List[Dict[str, Any]]) -> List[Document]:
        documents = build_documents_from_search_results(search_results)
        return self._ingest(documents)

    def ingest_pdf_results(self, pdf_results: List[Dict[str, Any]]) -> List[Document]:
        documents = [load_pdf_result(item) for item in pdf_results if item.get("text")]
        return self._ingest(documents)

    def _ingest(self, documents: List[Document]) -> List[Document]:
        if not documents:
            return []
        chunks = chunk_documents(documents)
        add_documents(chunks, vectorstore=self.vectorstore)
        logger.info(f"Ingested {len(documents)} documents into {len(chunks)} chunks")
        return chunks

    def retrieve(self, queries: List[str], k: int = None) -> List[Document]:
        return multi_query_retrieve(self.vectorstore, queries, k=k)
