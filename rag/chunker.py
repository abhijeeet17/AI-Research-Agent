from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config.settings import settings


def get_splitter(chunk_size: int = None, chunk_overlap: int = None) -> RecursiveCharacterTextSplitter:
    return RecursiveCharacterTextSplitter(
        chunk_size=chunk_size or settings.chunk_size,
        chunk_overlap=chunk_overlap or settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def chunk_documents(documents: List[Document]) -> List[Document]:
    splitter = get_splitter()
    chunks: List[Document] = []
    for doc in documents:
        if not doc.page_content.strip():
            continue
        split_docs = splitter.split_documents([doc])
        for index, split_doc in enumerate(split_docs):
            split_doc.metadata["chunk_index"] = index
            chunks.append(split_doc)
    return chunks
