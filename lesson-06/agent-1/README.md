# Lesson 6 — Reranking (cross-encoder layer)

Adds a reranking stage on top of the lesson-5 hybrid (BM25 + dense) pipeline and
compares four retrieval modes over the same 30-ticket corpus.

## What it demos

- **Dense** — Chroma + Jina v3 embeddings.
- **Hybrid** — BM25 + dense fused via Reciprocal Rank Fusion.
- **Hybrid + Jina Reranker API** — hybrid narrows to 15, Jina v2 cross-encoder picks 5.
- **Hybrid + Local Reranker** — same shape, local `ms-marco-MiniLM-L-6-v2` via
  `sentence-transformers`.

Three engineered queries:

1. **Reranker wins** — a paraphrased query where hybrid ranks the right
   ticket mid-list; the cross-encoder promotes it to rank 1.
2. **Reranker neutral** — a clear lexical+semantic match; hybrid already ranks
   it at 1 and the reranker keeps it there.
3. **GIGO** — query about content not in the corpus. Reranker scores all
   candidates near zero. Demonstrates that a reranker can only reorder what
   the retriever found.

Each run prints a side-by-side top-5 table plus wall-clock latency per mode.

## Prereqs

- `JINA_API_KEY` — either in `./.env` or `../../lesson-04/agent-1/.env`
  (we fall back to that one, same as lesson 5).
- Python 3.10+ recommended.

## Run

```bash
cd lesson-06/agent-1
pip install -r requirements.txt
python main.py
```

First run will embed the 30 tickets into Chroma and download the local
reranker model (~90 MB from HuggingFace). Subsequent runs reuse both.

If the local reranker download is blocked or too slow on your machine:

```bash
SKIP_LOCAL_RERANKER=1 python main.py
```

The dense, hybrid, and API-reranker columns will still work.

## What to notice

- On Query A the correct ticket moves several ranks up once the reranker
  sees the query and doc jointly.
- On Query B the reranker adds latency but not accuracy — reranking isn't a
  universal boost.
- On Query C every reranker score is tiny (near zero). With a calibrated
  reranker you'd set a threshold and abstain; with raw scores you can't.

## Files

- `main.py` — all four retrieval modes + the three-query demo.
- `data/tickets.json` — 20 tickets from lesson 5 + 10 new adversarial ones.
- `requirements.txt` — deps.
- `.env.example` — the one key you need.
