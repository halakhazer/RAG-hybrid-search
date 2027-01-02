"""Evaluation runner: score the pipeline over the golden set and print an ablation.

Two evaluations:

* Retrieval ablation - for each retrieval mode (dense / sparse / hybrid /
  hybrid_rerank), measure retrieval recall@k and hit-rate against the golden set's
  expected_sources. This is the headline "hybrid beats dense-only" comparison.
* End-to-end - run the full pipeline and measure answer correctness (LLM-judged),
  citation accuracy, and abstain accuracy.

Run as a module:
    python -m eval.runner                       # retrieval ablation only
    python -m eval.runner --full                # also run the end-to-end metrics
    python -m eval.runner --name v0.1_baseline  # save results under that name
"""
from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from app.config import settings
from app.pipeline import AnswerResult, answer_question
from app.retrieval import HybridRetriever
from app.stores.dense import DenseStore
from app.stores.sparse import SparseStore
from eval.dataset import EvalCase, load_cases
from eval.metrics import (
    abstain_correct,
    answer_correct,
    citation_accuracy,
    retrieval_hit,
    retrieval_recall,
)

logger = logging.getLogger(__name__)

_MODES = ("dense", "sparse", "hybrid", "hybrid_rerank")
_RESULTS_DIR = Path(__file__).resolve().parent / "results"


@dataclass
class RetrievalScore:
    mode: str
    recall_at_k: float
    hit_rate: float
    n: int


@dataclass
class PipelineScore:
    answer_correct: float | None
    citation_accuracy: float | None
    abstain_accuracy: float
    n: int


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _mean_or_none(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def evaluate_retrieval(
    cases: list[EvalCase],
    retrieve_fn: Callable[[str, str, int], Iterable[str]],
    modes: tuple[str, ...],
    k: int,
) -> dict[str, RetrievalScore]:
    """Score retrieval per mode over cases that have expected_sources."""
    sourced = [c for c in cases if c.expected_sources]
    scores: dict[str, RetrievalScore] = {}
    for mode in modes:
        recalls, hits = [], []
        for case in sourced:
            retrieved = set(retrieve_fn(mode, case.question, k))
            recalls.append(retrieval_recall(retrieved, case.expected_sources))
            hits.append(1.0 if retrieval_hit(retrieved, case.expected_sources) else 0.0)
        scores[mode] = RetrievalScore(mode, _mean(recalls), _mean(hits), len(sourced))
    return scores


def evaluate_pipeline(
    cases: list[EvalCase], answer_fn: Callable[[str], AnswerResult]
) -> PipelineScore:
    """Run the full pipeline over every case and aggregate end-to-end metrics."""
    correct, coverage, abstain = [], [], []
    for case in cases:
        result = answer_fn(case.question)
        abstain.append(1.0 if abstain_correct(result.low_confidence, case.answerable) else 0.0)
        acc = citation_accuracy(result.citations)
        if acc is not None:
            coverage.append(acc)
        if case.answerable and case.type != "ambiguous":
            verdict = answer_correct(case.question, case.reference_answer, result.answer)
            if verdict is not None:
                correct.append(1.0 if verdict else 0.0)
    return PipelineScore(
        answer_correct=_mean_or_none(correct),
        citation_accuracy=_mean_or_none(coverage),
        abstain_accuracy=_mean(abstain),
        n=len(cases),
    )


def format_retrieval_table(scores: dict[str, RetrievalScore], k: int) -> str:
    lines = [
        f"Retrieval ablation (recall@{k}, hit-rate over {next(iter(scores.values())).n} sourced cases)",
        f"{'mode':<16}{'recall@k':>12}{'hit-rate':>12}",
    ]
    for mode, s in scores.items():
        lines.append(f"{mode:<16}{s.recall_at_k:>11.0%} {s.hit_rate:>11.0%}")
    return "\n".join(lines)


def _make_retrieve_fn(
    dense: DenseStore, sparse: SparseStore, hybrid: HybridRetriever
) -> Callable[[str, str, int], list[str]]:
    def retrieve(mode: str, query: str, k: int) -> list[str]:
        if mode == "dense":
            results = dense.query(query, k)
        elif mode == "sparse":
            results = sparse.query(query, k)
        elif mode == "hybrid":
            results = hybrid.search(query, top_n=k)
        elif mode == "hybrid_rerank":
            results = hybrid.retrieve(query, top_k=k)
        else:
            raise ValueError(f"Unknown retrieval mode: {mode}")
        return [r.source for r in results if r.source]

    return retrieve


def _save(name: str, payload: dict) -> Path:
    _RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = _RESULTS_DIR / f"{name}.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline over the golden set.")
    parser.add_argument("--full", action="store_true", help="Also run end-to-end pipeline metrics (uses the LLM).")
    parser.add_argument("--name", default="latest", help="Name for the saved results file.")
    parser.add_argument("--golden", default=None, help="Question set (default: eval/golden.json).")
    parser.add_argument("--k", type=int, default=settings.final_top_k, help="Retrieval depth (recall@k).")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

    cases = load_cases(args.golden)
    dense, sparse = DenseStore(), SparseStore()
    hybrid = HybridRetriever(dense=dense, sparse=sparse)

    retrieval = evaluate_retrieval(cases, _make_retrieve_fn(dense, sparse, hybrid), _MODES, args.k)
    print(format_retrieval_table(retrieval, args.k))

    payload = {
        "name": args.name,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "k": args.k,
        "config": {"dense_weight": settings.dense_weight, "sparse_weight": settings.sparse_weight,
                   "rrf_k": settings.rrf_k, "chunk_strategy": settings.chunk_strategy,
                   "llm_model": settings.llm_model},
        "retrieval": {m: asdict(s) for m, s in retrieval.items()},
    }

    if args.full:
        pipeline_score = evaluate_pipeline(cases, answer_question)
        payload["pipeline"] = asdict(pipeline_score)
        print()
        print(f"End-to-end (n={pipeline_score.n}): "
              f"answer_correct={pipeline_score.answer_correct}, "
              f"citation_accuracy={pipeline_score.citation_accuracy}, "
              f"abstain_accuracy={pipeline_score.abstain_accuracy:.0%}")

    path = _save(args.name, payload)
    print(f"\nSaved results to {path}")


if __name__ == "__main__":
    main()