"""Tests for app.chunking: strategy switching, overlap, metadata, and edges."""
from __future__ import annotations

import pytest

from app.chunking import (
    AVAILABLE_STRATEGIES,
    chunk_document,
    chunk_documents,
)
from app.config import settings
from app.loaders import LoadedDocument


def _doc(
    text: str,
    source: str = "doc.md",
    filetype: str = "md",
    page: int | None = None,
) -> LoadedDocument:
    """Build a LoadedDocument for tests without touching the filesystem."""
    return LoadedDocument(
        text=text, source=source, path=f"/x/{source}", filetype=filetype, page=page
    )


@pytest.fixture
def small(monkeypatch):
    """Shrink chunk size/overlap so short test inputs still split."""
    monkeypatch.setattr(settings, "chunk_size", 100)
    monkeypatch.setattr(settings, "chunk_overlap", 20)
    return settings


def test_core_strategies_are_available():
    assert {"fixed", "recursive"} <= AVAILABLE_STRATEGIES


def test_unknown_strategy_raises():
    with pytest.raises(ValueError):
        chunk_document(_doc("hello"), strategy="semantic")


@pytest.mark.parametrize("text", ["", "   ", "\n\n\t"])
@pytest.mark.parametrize("strategy", ["fixed", "recursive"])
def test_blank_document_yields_no_chunks(text, strategy):
    assert chunk_document(_doc(text, filetype="txt"), strategy=strategy) == []


def test_fixed_chunks_overlap_by_configured_amount(small):
    # Position-encoded, non-periodic text so overlap equality is meaningful.
    text = "".join(f"{i:04d}" for i in range(100))  # 400 chars
    chunks = chunk_document(_doc(text, filetype="txt"), strategy="fixed")
    assert len(chunks) > 1
    overlap = small.chunk_overlap
    for current, following in zip(chunks, chunks[1:]):
        assert current.text[-overlap:] == following.text[:overlap]


def test_fixed_chunks_respect_max_size(small):
    chunks = chunk_document(_doc("A" * 500, filetype="txt"), strategy="fixed")
    assert chunks
    assert all(c.char_count <= small.chunk_size for c in chunks)


def test_char_count_matches_text_length(small):
    chunks = chunk_document(_doc("word " * 100, filetype="txt"), strategy="recursive")
    assert chunks
    assert all(c.char_count == len(c.text) for c in chunks)


def test_chunk_index_is_contiguous_from_zero(small):
    chunks = chunk_document(_doc("A" * 500, filetype="txt"), strategy="fixed")
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_chunk_ids_are_deterministic_and_unique(small):
    doc = _doc("A" * 500, source="a.txt", filetype="txt")
    first = [c.chunk_id for c in chunk_document(doc, strategy="fixed")]
    second = [c.chunk_id for c in chunk_document(doc, strategy="fixed")]
    assert first == second               # re-chunking is idempotent
    assert len(set(first)) == len(first)  # ids are unique


def test_recursive_attaches_section_labels():
    md = "# Title\n\nIntro.\n\n## Alpha\n\nAlpha body.\n\n## Beta\n\nBeta body."
    chunks = chunk_document(_doc(md), strategy="recursive")
    labels = {c.section for c in chunks}
    assert any(lbl and "Alpha" in lbl for lbl in labels)
    assert any(lbl and "Beta" in lbl for lbl in labels)
    assert any(lbl and " > " in lbl for lbl in labels)  # hierarchy is joined


def test_fixed_strategy_has_no_section(small):
    chunks = chunk_document(_doc("A" * 300, filetype="txt"), strategy="fixed")
    assert chunks
    assert all(c.section is None for c in chunks)


def test_page_is_carried_into_chunk_and_id():
    doc = _doc("Some page text about ATLAS-429.", source="a.pdf", filetype="pdf", page=3)
    chunks = chunk_document(doc, strategy="recursive")
    assert chunks
    assert all(c.page == 3 for c in chunks)
    assert all("::3::" in c.chunk_id for c in chunks)


def test_as_metadata_drops_none_and_keeps_present_fields():
    chunks = chunk_document(_doc("# Heading\n\nbody text here"), strategy="recursive")
    meta = chunks[0].as_metadata()
    assert "page" not in meta                       # None -> dropped for Chroma
    assert meta["source"] == "doc.md"
    assert meta["chunk_strategy"] == "recursive"
    assert "section" in meta                         # present -> kept


def test_defaults_to_configured_strategy(small, monkeypatch):
    monkeypatch.setattr(settings, "chunk_strategy", "fixed")
    chunks = chunk_document(_doc("A" * 300, filetype="txt"))  # no strategy arg
    assert chunks
    assert all(c.chunk_strategy == "fixed" for c in chunks)


def test_chunk_documents_flattens_batch(small):
    docs = [
        _doc("A" * 300, source="a.txt", filetype="txt"),
        _doc("B" * 300, source="b.txt", filetype="txt"),
    ]
    chunks = chunk_documents(docs, strategy="fixed")
    assert {c.source for c in chunks} == {"a.txt", "b.txt"}


def test_same_file_name_in_different_folders_gets_distinct_ids():
    first = LoadedDocument(text="one", source="README.md", path="/x/hr/README.md", filetype="md")
    second = LoadedDocument(text="two", source="README.md", path="/x/it/README.md", filetype="md")
    ids = [c.chunk_id for c in chunk_documents([first, second])]
    assert len(set(ids)) == 2
