# Lesson 7 — Query Understanding

Four query rewriting strategies plus an LLM router, evaluated on the lesson 6 hard set. The teaching arc: lesson 6's reranker failed on negation and cross-cutting queries because the **query embedding** was wrong. Reranking can only reorder what retrieval found. This lesson fixes things at the **query layer** — before retrieval — using the 2026 adaptive RAG playbook.

## What's in here

| File | What it does |
| --- | --- |
| `retrieval.py` | Hybrid (dense + BM25 + RRF) retrieval primitives, copied from lesson 6 minus the rerank stage. Adds `search_dense_with_embedding` so HyDE can feed in its own vector. |
| `query_understanding.py` | The four rewrite strategies + the LLM router + the orchestrator that picks the right retrieval fan-out shape per strategy. |
| `main.py` | CLI: pick a strategy (or `auto`), run a query, see the rewrite reasoning + top-K hits. |
| `eval.py` | Runs all five strategies (incl. `auto`) on `eval_hard.json` and prints a side-by-side recovery table. Writes `eval_output.json`. |
| `eval_hard.json` | The 6-question hard set carried over from lesson 6. |

## Setup

```bash
pip install -r requirements.txt
```

Env vars: `JINA_API_KEY` and `GROQ_API_KEY`. The code falls back to `lesson-04/agent-1/.env` if a local `.env` is missing — same convention as lessons 5/6.

## Three demos

### 1. Negation — passthrough vs HyDE

```bash
python main.py --query "which baked recipe does NOT use any garlic at all?" --strategy passthrough
python main.py --query "which baked recipe does NOT use any garlic at all?" --strategy hyde
```

Passthrough returns Caesar salad at rank 1 (it has the strongest "garlic" signal — bi-encoders famously fail on negation). HyDE generates a hypothetical answer paragraph that explicitly says "the chocolate-chip-cookies recipe ... does not contain any garlic" and embeds THAT — putting cookies at rank 1.

### 2. Cross-cutting — passthrough vs decomposition

```bash
python main.py --query "which recipe has the longest single hands-off cooking step?" --strategy passthrough
python main.py --query "which recipe has the longest single hands-off cooking step?" --strategy decomposition
```

Passthrough already gets miso-ramen at rank 1 here — the lexical/semantic blend is enough. Decomposition shows what you'd do if it didn't: split into per-recipe sub-questions, retrieve each, RRF-fuse for guaranteed coverage.

### 3. The full eval

```bash
python eval.py
```

Prints aggregate metrics for all five strategies plus a per-question breakdown showing which strategy won each query and what `auto` picked.

## Tour

http://localhost:5391/tour/dda9e552-4b6a-4875-8795-27e31d14f920
