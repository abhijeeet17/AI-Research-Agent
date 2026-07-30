from langchain_core.embeddings import Embeddings
from config.llm_factory import get_embeddings


def get_embedding_model() -> Embeddings:
    return get_embeddings()
