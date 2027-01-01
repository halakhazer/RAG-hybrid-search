"""Tests for the ingestion orchestrator, using fake stores."""
from __future__ import annotations

import pytest

import app.stores.dense as dense_module
from app.config import settings
from app.ingest import _parse_args, build_index
from app.stores.dense import DenseStore
from app.stores.sparse import SparseStore


class _FakeStore:
    """Records what was added / reset, standing in for Dense/Sparse stores."""

    def __init__(self) -> None:
        self.added: list = []
        self.reset_called = False

    def add(self, chunks) -> None:
        self.added.extend(chunks)

    def reset(self) -> None:
        self.reset_called = True
        self.added = []

    def prune(self, root, keep_ids) -> None:
        pass

    def count(self) -> int:
        return len(self.added)


@pytest.fixture
def tiny_corpus(tmp_path):
    (tmp_path / "a.md").write_text(
        "# Title\n\nAlpha content about services.\n\n## Section\n\nBeta body here.",
        encoding="utf-8",
    )
    return str(tmp_path)


def test_both_stores_receive_identical_chunks(tiny_corpus):
    dense, sparse = _FakeStore(), _FakeStore()
    build_index(path=tiny_corpus, strategy="recursive", dense=dense, sparse=sparse)
    assert dense.count() > 0
    assert [c.chunk_id for c in dense.added] == [c.chunk_id for c in sparse.added]


def test_reset_flag_resets_both_stores(tiny_corpus):
    dense, sparse = _FakeStore(), _FakeStore()
    build_index(path=tiny_corpus, reset=True, dense=dense, sparse=sparse)
    assert dense.reset_called and sparse.reset_called
    assert dense.count() > 0  # still indexed after the reset


def test_empty_corpus_indexes_nothing(tmp_path):
    dense, sparse = _FakeStore(), _FakeStore()
    build_index(path=str(tmp_path), dense=dense, sparse=sparse)  # empty dir
    assert dense.count() == 0 and sparse.count() == 0


def test_parse_args_defaults():
    args = _parse_args([])
    assert args.path is None and args.strategy is None and args.reset is False


def test_parse_args_reads_flags():
    args = _parse_args(["--path", "docs", "--strategy", "fixed", "--reset"])
    assert args.path == "docs" and args.strategy == "fixed" and args.reset is True


def test_parse_args_rejects_unknown_strategy():
    with pytest.raises(SystemExit):  # argparse exits on invalid choice
        _parse_args(["--strategy", "semantic"])


@pytest.fixture
def real_stores(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "chroma_persist_dir", str(tmp_path / "chroma"))
    monkeypatch.setattr(settings, "bm25_persist_dir", str(tmp_path / "bm25"))
    monkeypatch.setattr(dense_module, "embed_texts", lambda texts: [[1.0, 0.0]] * len(texts))
    return DenseStore(), SparseStore()


def _texts(sparse):
    return sorted(record["text"] for record in sparse._records)


def test_reindex_drops_removed_sections_and_files(tmp_path, real_stores):
    dense, sparse = real_stores
    docs, other = tmp_path / "docs", tmp_path / "other"
    docs.mkdir()
    other.mkdir()
    (docs / "a.md").write_text("# A\nkept\n# B\nretired", encoding="utf-8")
    (docs / "gone.md").write_text("deleted later", encoding="utf-8")
    (other / "o.md").write_text("indexed separately", encoding="utf-8")
    build_index(path=str(other), dense=dense, sparse=sparse)
    build_index(path=str(docs), dense=dense, sparse=sparse)

    (docs / "a.md").write_text("# A\nkept", encoding="utf-8")
    (docs / "gone.md").unlink()
    build_index(path=str(docs), dense=dense, sparse=sparse)

    assert _texts(sparse) == ["# A\nkept", "indexed separately"]
    assert dense.count() == 2


def test_reindexing_one_file_leaves_the_others(tmp_path, real_stores):
    dense, sparse = real_stores
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("first", encoding="utf-8")
    (tmp_path / "docs" / "b.md").write_text("second", encoding="utf-8")
    build_index(path=str(tmp_path / "docs"), dense=dense, sparse=sparse)
    build_index(path=str(tmp_path / "docs" / "a.md"), dense=dense, sparse=sparse)
    assert _texts(sparse) == ["first", "second"]
    assert dense.count() == 2
