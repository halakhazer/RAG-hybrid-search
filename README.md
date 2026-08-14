# RAG Pipeline with Hybrid Search Over Internal Docs

A Retrieval-Augmented Generation service: ingests internal
documentation, indexes it with **both** dense (vector) and sparse (BM25) search,
retrieves with **hybrid fusion + reranking**, and generates **grounded answers
with verified inline citations**.

## Stack

Python 3.11 · OpenAI `text-embedding-3-small` · ChromaDB (embedded) ·
BM25 (`rank_bm25`) · Claude Sonnet (swappable) · LangChain text splitters ·
FastAPI · Docker. All settings are env-driven via `app/config.py`.

## Quickstart (local)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then fill in your API keys
uvicorn app.api:app --reload
```

Check it's alive:

```bash
curl localhost:8000/health
```

## Quickstart (Docker)

```bash
cp .env.example .env          # fill in keys
docker compose up --build
curl localhost:8000/health
```