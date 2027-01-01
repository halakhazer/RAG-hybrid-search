"""Ingestion entry point into dense + sparse stores.
Both stores are fed the *same* chunk set, which is what keeps them in sync.
"""
from __future__ import annotations

import argparse
import logging
from pathlib import Path

from app.chunking import AVAILABLE_STRATEGIES, chunk_documents
from app.config import settings
from app.loaders import load_path
from app.stores.dense import DenseStore
from app.stores.sparse import SparseStore

logger = logging.getLogger(__name__)

def build_index(
    path: str | None = None,
    strategy: str | None = None,
    reset: bool = False,
    dense: DenseStore | None = None,
    sparse: SparseStore | None = None,
) -> tuple[DenseStore, SparseStore]:
    """Load documents, chunk them, and index into both stores."""
    path = path or settings.corpus_path
    dense = dense or DenseStore()
    sparse = sparse or SparseStore()

    if reset:
        dense.reset()
        sparse.reset()

    documents = load_path(path)
    chunks = chunk_documents(documents, strategy=strategy)
    if not chunks:
        logger.warning("No chunks produced from %s; nothing to index.", path)

    # Same chunk set into both indexes
    dense.add(chunks)
    sparse.add(chunks)

    # Then drop what this path no longer produces (edited or deleted content).
    root = Path(path).resolve()
    keep_ids = {chunk.chunk_id for chunk in chunks}
    dense.prune(root, keep_ids)
    sparse.prune(root, keep_ids)
    logger.info(
        "Indexed %d chunk(s) from %s | dense=%d sparse=%d",
        len(chunks),
        path,
        dense.count(),
        sparse.count(),
    )
    return dense, sparse


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build dense + sparse search indexes."
    )
    parser.add_argument(
        "--path", default=None, help="File or directory to index (default: configured corpus)."
    )
    parser.add_argument(
        "--strategy",
        default=None,
        choices=sorted(AVAILABLE_STRATEGIES),
        help="Chunking strategy (default: configured).",
    )
    parser.add_argument(
        "--reset", action="store_true", help="Clear both stores before indexing."
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    build_index(path=args.path, strategy=args.strategy, reset=args.reset)


if __name__ == "__main__":
    main()