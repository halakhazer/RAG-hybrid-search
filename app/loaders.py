"""Document loaders: turn source files into normalized plaintext with metadata.

Supports Markdown, plain text, and PDF;
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

logger = logging.getLogger(__name__)


@dataclass
class LoadedDocument:
    """One unit of loaded source text with its provenance.

    For Markdown/text this is the whole file. For PDFs we emit one
    ``LoadedDocument`` per page so that ``page`` can flow through to citations.
    """

    text: str
    source: str                # file name
    path: str                  
    filetype: str              # extension without the dot ("md", "pdf", """txt")
    page: int | None = None    # 1-indexed page number for PDFs, else None


def _normalize(text: str) -> str:
    """Normalize whitespace without destroying meaningful structure.

    Converts line endings to ``\\n``, strips trailing spaces per line, and
    collapses runs of 3+ blank lines to 2. Markdown headers and paragraph
    breaks survive so structure-aware chunking can rely on them.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _load_text_file(path: Path) -> list[LoadedDocument]:
    """Load a plain-text or Markdown file as a single document."""
    text = _normalize(path.read_text(encoding="utf-8"))
    if not text:
        return []
    return [
        LoadedDocument(
            text=text,
            source=path.name,
            path=str(path.resolve()),
            filetype=path.suffix.lstrip(".").lower(),
        )
    ]


def _load_pdf_file(path: Path) -> list[LoadedDocument]:
    """Load a PDF as one document per page, preserving page numbers."""
    reader = PdfReader(str(path))
    documents: list[LoadedDocument] = []
    for page_number, page in enumerate(reader.pages, start=1):
        text = _normalize(page.extract_text() or "")
        if not text:
            continue
        documents.append(
            LoadedDocument(
                text=text,
                source=path.name,
                path=str(path.resolve()),
                filetype="pdf",
                page=page_number,
            )
        )
    return documents


# extension (lowercase, no dot) -> loader function.
_LOADERS = {
    "md": _load_text_file,
    "txt": _load_text_file,
    "pdf": _load_pdf_file,
}

SUPPORTED_EXTENSIONS = frozenset(_LOADERS)


def _extension(path: Path) -> str:
    """Return a file's lowercase extension without the leading dot."""
    return path.suffix.lstrip(".").lower()


def load_file(path: Path) -> list[LoadedDocument]:
    """Load a single file, dispatching on its extension.

    Returns an empty list for unsupported types or unreadable files (a warning
    is logged); it never raises for one bad file, so a batch can continue.
    """
    loader = _LOADERS.get(_extension(path))
    if loader is None:
        logger.warning("Skipping unsupported file type: %s", path)
        return []
    try:
        return loader(path)
    except Exception:  
        logger.exception("Failed to load %s", path)
        return []


def load_path(path: str | Path) -> list[LoadedDocument]:
    """Load a single file, or every supported file under a directory (recursive).

    Files are visited in sorted order for deterministic, reproducible output.
    """
    root = Path(path)
    if root.is_file():
        return load_file(root)
    if not root.is_dir():
        raise FileNotFoundError(f"No such file or directory: {root}")

    documents: list[LoadedDocument] = []
    for file_path in sorted(root.rglob("*")):
        if file_path.is_file() and _extension(file_path) in SUPPORTED_EXTENSIONS:
            documents.extend(load_file(file_path))

    logger.info("Loaded %d document unit(s) from %s", len(documents), root)
    return documents