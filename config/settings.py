import os
from dataclasses import dataclass, field
from typing import Literal, Optional
from dotenv import load_dotenv

load_dotenv()

LLMProvider = Literal["openai", "gemini", "anthropic", "groq"]
EmbeddingProvider = Literal["openai", "huggingface"]


@dataclass
class Settings:
    llm_provider: LLMProvider = os.getenv("LLM_PROVIDER", "openai")
    llm_model: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    llm_temperature: float = float(os.getenv("LLM_TEMPERATURE", "0.2"))

    embedding_provider: EmbeddingProvider = os.getenv("EMBEDDING_PROVIDER", "openai")
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")

    openai_api_key: Optional[str] = os.getenv("OPENAI_API_KEY")
    anthropic_api_key: Optional[str] = os.getenv("ANTHROPIC_API_KEY")
    google_api_key: Optional[str] = os.getenv("GOOGLE_API_KEY")
    groq_api_key: Optional[str] = os.getenv("GROQ_API_KEY")

    tavily_api_key: Optional[str] = os.getenv("TAVILY_API_KEY")
    youtube_api_key: Optional[str] = os.getenv("YOUTUBE_API_KEY")

    chroma_persist_dir: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_store")
    chroma_collection_name: str = os.getenv("CHROMA_COLLECTION_NAME", "research_agent")

    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))

    max_search_results: int = int(os.getenv("MAX_SEARCH_RESULTS", "5"))
    retrieval_top_k: int = int(os.getenv("RETRIEVAL_TOP_K", "6"))

    max_retries: int = int(os.getenv("MAX_RETRIES", "2"))

    fields: dict = field(default_factory=dict)


settings = Settings()
