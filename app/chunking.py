"""Chunking splits LoadedDocuments into retrievable Chunks.

Two strategies are available and switchable via ``settings.chunk_strategy``:

* ``fixed``     - fixed-size character windows with overlap; structure-blind
                  baseline.
* ``recursive`` - structure-aware: split Markdown on headers to capture the
                  section, then size-limit each section. Non-Markdown falls back
                  to recursive splitting on paragraph/line/word boundaries.

Every chunk records which strategy produced it, so the strategies can be compared 
during evaluation.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

from langchain_text_splitters import (
    MarkdownHeaderTextSplitter,
    RecursiveCharacterTextSplitter,
)

from app.config import settings
from app.loaders import LoadedDocument

logger = logging.getLogger(__name__)

# Markdown header levels to split on, coarse -> fine.
_MARKDOWN_HEADERS = [("#", "h1"), ("##", "h2"), ("###", "h3")]


@dataclass
class Chunk:
    """A retrievable slice of a document plus the metadata that follows it
    through indexing, retrieval, and citation."""

    text: str
    chunk_id: str           # stable, deterministic id: "path::page::index"
    source: str             # originating file name
    chunk_index: int        # 0-based position within its loaded unit
    chunk_strategy: str     # which strategy produced it
    char_count: int         # len(text), kept for eval/analysis
    section: str | None = None   # heading path for structure-aware chunks
    page: int | None = None      # PDF page, carried from the loader
    path: str = ""               # originating file path, used to prune stale chunks

    def as_metadata(self) -> dict:
        """Return non-text fields as a flat dict for the vector store."""
        meta = {
            "chunk_id": self.chunk_id,
            "source": self.source,
            "chunk_index": self.chunk_index,
            "chunk_strategy": self.chunk_strategy,
            "char_count": self.char_count,
            "section": self.section,
            "page": self.page,
            "path": self.path,
        }
        return {key: value for key, value in meta.items() if value is not None}


def _section_label(metadata: dict) -> str | None:
    """Join the header hierarchy (h1 > h2 > h3) into a readable section path."""
    parts = [metadata[key] for key in ("h1", "h2", "h3") if metadata.get(key)]
    return " > ".join(parts) if parts else None


def _split_fixed(text: str, size: int, overlap: int) -> list[tuple[str, None]]:
    """Fixed-size character windows with overlap; ignores document structure."""
    splitter = RecursiveCharacterTextSplitter(
        separators = [""], chunk_size = size, chunk_overlap = overlap
    )
    return [(piece, None) for piece in splitter.split_text(text)]


def _split_recursive(
    doc: LoadedDocument, size: int, overlap: int
) -> list[tuple[str, str | None]]:
    """Structure-aware split.

    For Markdown: split on headers first (capturing the section), then size-limit
    each section. For other types: recursive split on natural boundaries with no
    section label.
    """
    char_splitter = RecursiveCharacterTextSplitter(
        chunk_size = size, chunk_overlap = overlap
    )

    if doc.filetype != "md":
        return [(piece, None) for piece in char_splitter.split_text(doc.text)]

    header_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=_MARKDOWN_HEADERS, strip_headers=False
    )
    pieces: list[tuple[str, str | None]] = []
    for section in header_splitter.split_text(doc.text):
        label = _section_label(section.metadata)
        for piece in char_splitter.split_text(section.page_content):
            pieces.append((piece, label))
    return pieces


# strategy name -> function producing (text, section) pairs for a document.
_STRATEGIES = {
    "fixed": lambda doc, size, overlap: _split_fixed(doc.text, size, overlap),
    "recursive": _split_recursive,
}

AVAILABLE_STRATEGIES = frozenset(_STRATEGIES)


def chunk_document(doc: LoadedDocument, strategy: str | None = None) -> list[Chunk]:
    """Split one LoadedDocument into Chunks using the configured strategy."""
    strategy = strategy or settings.chunk_strategy
    splitter = _STRATEGIES.get(strategy)
    if splitter is None:
        raise ValueError(
            f"Unknown chunk strategy {strategy!r}. "
            f"Available: {sorted(AVAILABLE_STRATEGIES)}"
        )

    raw_pieces = splitter(doc, settings.chunk_size, settings.chunk_overlap)
    pieces = [(text.strip(), section) for text, section in raw_pieces]
    pieces = [(text, section) for text, section in pieces if text]

    chunks: list[Chunk] = []
    for index, (text, section) in enumerate(pieces):
        chunks.append(
            Chunk(
                text=text,
                chunk_id=f"{doc.path}::{doc.page or 0}::{index}",
                source=doc.source,
                chunk_index=index,
                chunk_strategy=strategy,
                char_count=len(text),
                section=section,
                page=doc.page,
                path=doc.path,
            )
        )
    return chunks


def chunk_documents(
    docs: list[LoadedDocument], strategy: str | None = None
) -> list[Chunk]:
    """Chunk a batch of LoadedDocuments into a single flat list of Chunks."""
    chunks: list[Chunk] = []
    for doc in docs:
        chunks.extend(chunk_document(doc, strategy))
    logger.info(
        "Produced %d chunk(s) from %d document unit(s) using %r strategy",
        len(chunks),
        len(docs),
        strategy or settings.chunk_strategy,
    )
    return chunks