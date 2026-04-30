# Lesson 9 — LLM Reranking + Eval-Driven Development with RAGAS

A self-contained project that adds **listwise LLM rerank** (RankGPT-style sliding window with Llama 3.1 8B on Groq) on top of the lesson 6 cross-encoder pipeline, then grades all three configs (baseline, llm_rerank, contextual_llm_rerank) with **RAGAS** (faithfulness + answer_relevancy via the `openai/gpt-oss-20b` judge — different family from the generator to avoid same-family circularity).

Eval defaults to `data/golden_set_10.json` (10-query subset, one per category) so the run survives Groq's free-tier daily token quota. The full 30-query set lives in `data/golden_set.json`; flip the path in `ragas_eval.py:GOLDEN_PATH` to use it once you have a paid Groq tier.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# single-query inspection
python main.py --config baseline --query "how long do I bake the lasagna"
python main.py --config llm_rerank --query "which baked recipe does NOT use any garlic at all?"
python main.py --config contextual_llm_rerank --query "what temperature do I bake the cookies at"

# full eval — 10 queries × 3 configs × 2 metrics (~10 min on Groq free tier)
python ragas_eval.py
```

## Keys

`JINA_API_KEY` and `GROQ_API_KEY` must be set. Put them in a `.env` here, or rely on the fallback to `../../lesson-04/agent-1/.env`.

## First-run notes

- The `contextual_llm_rerank` config builds an LLM-blurb cache in `data/.context_cache.json` on first use. Subsequent runs are free.
- The cross-encoder downloads `cross-encoder/ms-marco-MiniLM-L-6-v2` (~80 MB) on first call.
- Groq free-tier has separate TPD buckets per model. We use 8B-instant for answer generation + LLM rerank (high TPD) and `openai/gpt-oss-20b` for the RAGAS judge (different family from the generator, separate TPD bucket).

## Files

- `retrieval.py` — Jina embeddings, Chroma, BM25, RRF, cross-encoder.
- `contextual_index.py` — Anthropic-style contextual blurbs + JSON cache.
- `llm_rerank.py` — listwise sliding-window LLM rerank.
- `pipeline.py` — the three configs + answer generation.
- `ragas_eval.py` — RAGAS over the golden set.
- `main.py` — single-query CLI.
- `data/golden_set.json` — 30 queries with reference answers (full set, paid-tier).
- `data/golden_set_10.json` — 10-query subset, one per category (free-tier default).
- `evals/` — per-config RAGAS results + summary table.
