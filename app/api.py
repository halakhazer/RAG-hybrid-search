"""FastAPI entrypoint."""
from fastapi import FastAPI

from app.config import settings

app = FastAPI(title=settings.app_name, version=settings.app_version)


@app.get("/health")
async def health() -> dict:
    """Liveness + a non-secret snapshot of the active configuration."""
    return {
        "status": "ok",
        "app": settings.app_name,
        "version": settings.app_version,
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "embedding_model": settings.embedding_model,
        "chunk_strategy": settings.chunk_strategy,
        "collection": settings.chroma_collection,
    }
