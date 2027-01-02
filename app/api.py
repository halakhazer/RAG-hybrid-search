"""FastAPI entrypoint."""
import logging
from typing import Annotated

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, StringConstraints

from app.config import settings
from app.pipeline import answer_question

logger = logging.getLogger(__name__)

app = FastAPI(title=settings.app_name, version=settings.app_version)


class AskRequest(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]


# Response models expose only what a client needs. Chunk ids stay private because
# they contain server file paths.
class SourceOut(BaseModel):
    number: int
    source: str | None
    section: str | None
    page: int | None
    text: str


class CitationOut(BaseModel):
    number: int
    valid: bool
    supported: bool | None
    source: str | None
    section: str | None
    page: int | None
    snippet: str


class ConfidenceOut(BaseModel):
    retrieval: float | None
    coverage: float
    composite: float


class AskResponse(BaseModel):
    answer: str
    low_confidence: bool
    confidence: ConfidenceOut
    citations: list[CitationOut]
    sources: list[SourceOut]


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


# A plain ``def`` so the blocking pipeline runs in FastAPI's thread pool.
@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest):
    """Answer a question from the indexed documents, with verified citations."""
    try:
        result = answer_question(request.question)
    except Exception:
        logger.exception("Failed to answer question")
        raise HTTPException(
            status_code=502, detail="Could not answer the question; see the server logs."
        ) from None
    return AskResponse.model_validate(result, from_attributes=True)
