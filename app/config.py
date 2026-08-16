"""Central configuration. Everything tunable lives here and is env-overridable.

Reads from environment variables and an optional .env file (see .env.example).
"""
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # --- Providers (keys come from env / .env) ---
    openai_api_key: str = ""        # used for embeddings
    anthropic_api_key: str = ""     # used for the default LLM

    # --- Models ---
    embedding_model: str = "text-embedding-3-small"
    llm_provider: str = "anthropic"   # "anthropic" | "openai"
    llm_model: str = "claude-sonnet-4-6"

    # --- Corpus / storage ---
    corpus_path: str = "./corpus"
    chroma_persist_dir: str = "./.chroma"
    chroma_collection: str = "internal_docs"
    bm25_persist_dir: str = "./.bm25"

    # --- Chunking ---
    chunk_strategy: str = "recursive"   # "fixed" | "recursive" 
    chunk_size: int = 800
    chunk_overlap: int = 120

    # --- Retrieval (hybrid + fusion + rerank) ---
    k_dense: int = 10
    k_sparse: int = 10
    rrf_k: int = 60             
    dense_weight: float = 0.7
    sparse_weight: float = 0.3
    rerank_top_n: int = 20      
    final_top_k: int = 5        

    # --- Generation / confidence ---
    retrieval_confidence_threshold: float = 0.35

    # --- App meta ---
    app_name: str = "rag-hybrid"
    app_version: str = "0.1.0"


@lru_cache
def get_settings() -> Settings:
    return Settings()

settings = get_settings()