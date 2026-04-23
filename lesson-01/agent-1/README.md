# Lesson 1 — Embeddings

A tiny semantic search over 8 movie plots. You write a query like `"a heist in space"` and the script ranks the plots by meaning, not keywords.

The active code uses **Jina's embedding API** — free tier, no credit card, 10M tokens on signup. The **OpenAI version is kept commented** in `main.py` so you can see how the same concept maps to a different provider (and swap back anytime).

## Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export JINA_API_KEY=jina_...
python3 main.py
```

Get a free key at [jina.ai](https://jina.ai).

## What you'll see

Two ranked lists: one using Jina's full 1024-dim embeddings, and one using 512-dim Matryoshka-truncated embeddings. Compare the rankings — they're usually the same for the top results, but the 512-dim version is 2x smaller.

Change the `QUERY` constant at the top of `main.py` and re-run to explore.

## Swap back to OpenAI

1. In `main.py` — uncomment the OpenAI block and comment out the Jina block.
2. In `requirements.txt` — uncomment `openai==2.32.0`.
3. Use `OPENAI_API_KEY` instead of `JINA_API_KEY`, and change `dimensions=1024` to `dimensions=1536` (OpenAI's default for `text-embedding-3-small`).
