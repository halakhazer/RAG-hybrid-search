# rag-hybrid — RAG Pipeline with Hybrid Search Over Internal Docs

[![tests](https://github.com/halakhazer/RAG-hybrid-search/actions/workflows/tests.yml/badge.svg)](https://github.com/halakhazer/RAG-hybrid-search/actions/workflows/tests.yml)

A retrieval-augmented generation service that ingests documentation, indexes it
with **both** dense (vector) and sparse (BM25) search, retrieves with **hybrid
fusion + reranking**, and generates **grounded answers with verified inline
citations**, refusing to answer when the retrieved context doesn't support one.

> **Note on the corpus:** this repo ships a small **synthetic** corpus ("Helix
> Systems": HR, security, travel, office and on-call policies plus two internal
> API references), authored to exercise the pipeline and give the evaluation set clean
> ground truth. It is a deliberate test harness, not real company data.

## Status

Built in phases; each is runnable and tested.

- [x] **Ingestion & chunking**: multi-format loader (md/txt/pdf), switchable
  fixed / recursive (structure-aware) chunking strategies.
- [x] **Indexing**: OpenAI embeddings + ChromaDB (dense) and BM25 (sparse),
  kept in sync over the same chunks, with idempotent re-indexing.
- [x] **Hybrid retrieval**: dense + sparse fused via Reciprocal Rank Fusion,
  then an LLM-as-judge reranker.
- [x] **Grounded generation**: answers cite numbered sources with `[n]` markers.
- [x] **Citation verification**: structural checks plus LLM-judged support for
  each cited claim, and a composite confidence score with a not-found gate.
- [x] **Evaluation harness**: golden Q&A set + retrieval ablation
  (dense / sparse / hybrid / hybrid+rerank) and end-to-end metrics.
- [x] **API service (FastAPI)**: `POST /ask` and `GET /health`.
- [ ] **Dashboard / UI**: *planned, not yet implemented.*
- [x] **Containerization**: Dockerfile and docker-compose with persistent
  dense and sparse indexes.

## Architecture

```
documents ─► load ─► chunk ─► ┌─ embed ─► ChromaDB (dense) ─┐
                              └─ tokenize ─► BM25 (sparse) ──┤
                                                            ▼
query ─────────────────────────────────► dense + sparse ─► RRF fusion ─► rerank
                                                                            ▼
                                          grounded generation ◄── top-k chunks
                                                    ▼
                              answer + verified citations + confidence
```

## Tech stack

Python 3.11 · OpenAI `text-embedding-3-small` · ChromaDB · BM25 (`rank_bm25`) ·
Claude (generation, reranking, and citation/answer judging) · LangChain text
splitters · pytest. All settings are env-driven via `app/config.py`.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # add your OPENAI_API_KEY and ANTHROPIC_API_KEY
python -m app.ingest --reset  # build the dense + sparse indexes
```

Ask a question end-to-end:

```bash
python -c "from app.pipeline import answer_question; r = answer_question('how much vacation do I get and can I carry days over?'); print(r.answer)"
```

Or serve it over HTTP (interactive docs at `http://localhost:8000/docs`):

```bash
uvicorn app.api:app
curl -X POST http://localhost:8000/ask -H "Content-Type: application/json" \
  -d '{"question": "How many vacation days do I get?"}'
```

The API has no authentication and every question costs model calls, so keep it
local.

Run the evaluation:

```bash
python -m eval.runner            # retrieval ablation (embeddings only)
python -m eval.runner --full     # add end-to-end metrics (uses the LLM)
```

Run the tests (offline, no API key needed):

```bash
python -m pytest -q
```

## Docker

```bash
cp .env.example .env                                  # add your API keys
docker compose run --rm api python -m app.ingest      # build the indexes
docker compose up --build                             # http://localhost:8000/docs
```

## Layout

```
app/
  config.py        # env-driven settings
  loaders.py       # multi-format document loading
  chunking.py      # fixed / recursive chunking strategies
  embeddings.py    # OpenAI embedding wrapper
  llm.py           # provider-agnostic LLM wrapper (default Claude)
  prompts.py       # loads prompts from prompts/
  stores/
    dense.py       # ChromaDB vector store
    sparse.py      # BM25 keyword store
  retrieval.py     # hybrid search + RRF fusion + rerank
  rerank.py        # LLM-as-judge reranker
  generation.py    # grounded answer generation
  citations.py     # citation verification
  pipeline.py      # end-to-end: retrieve -> generate -> verify -> score
  ingest.py        # CLI indexer
prompts/           # model prompts (one file per prompt)
corpus/            # synthetic sample documents
eval/              # golden set, metrics, runner
tests/             # test suite
```

## Design notes

- **Hybrid fusion** uses RRF (rank-based), so cosine and BM25 scores combine without normalization.
- **BM25 tokenization** preserves identifiers like `ATLAS-429` and
  `ATLAS_TIMEOUT_MS` as single tokens, so exact-term queries hit.
- **Citation verification** distinguishes structurally invalid citations
  (hallucinated `[n]`) from unsupported ones, and degrades gracefully if the
  judge call fails.
- **Not-found gate** uses the best retrieved chunk's relevance, so a question with
  one strongly relevant chunk isn't wrongly refused.

### Evaluation caveat

The synthetic corpus is small (8 documents, 40 chunks), with deliberately
similar documents (two APIs, employee and contractor terms). Keyword search alone
already reaches 88% recall@1 and 97% recall@3, so compare the modes at low depth
(`--k 1`) and don't expect the numbers to carry over to a large corpus.

## Larger corpus: Kubernetes docs

For a harder test, build a corpus from 70 pages of the Kubernetes documentation
(workloads, networking, storage), pinned to one commit:

```bash
python -m eval.build_k8s_corpus                        # writes corpora/k8s/
python -m app.ingest --reset --path corpora/k8s        # replaces the current index
python -m eval.runner --golden eval/golden_k8s.json --k 1 --full --name k8s
```

`eval/golden_k8s.json` holds only a few starter questions, too few to compare
retrieval modes. Run `python -m app.ingest --reset` to go back to the small
corpus. The Kubernetes documentation is (c) The Kubernetes Authors,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## License

[MIT](LICENSE)