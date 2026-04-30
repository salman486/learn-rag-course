# Lesson 6 Challenge — Reranker on the Cooking RAG

## What you're building

Extend the cooking RAG with a **reranker stage** on top of hybrid retrieval. Then prove on a HARD eval set that the reranker measurably fixes hybrid's failures — not just on paper, but with a delta you can defend.

The lesson-5 hybrid scored ~1.0 MRR on the easy eval. The new `eval_hard.json` has 6 questions specifically engineered so that hybrid breaks down — paraphrase, negation, multi-recipe ambiguity, mid-chunk facts, cross-cutting comparisons, implicit/inferred queries. Hybrid will score below 0.8 MRR there. Your reranker should pull that up by **at least +0.15**.

You implement exactly one new function: `search_hybrid_rerank(query, top_k)`. Everything else (hybrid, BM25, dense, ingestion) is scaffolded from lesson 5 and already works.

## Pseudo-then-code workflow

Same pattern from the last four lessons — pseudo first, code second. The function is small enough that you should be able to write it in 5–6 lines of pseudocode that map 1:1 to Python. Before you touch the keyboard, decide:

- **How big should `RERANK_OVERFETCH` be?** Default is 15. Bigger candidate pool means the reranker has more material to reorder, but cost grows linearly with `len(documents)` (you're paying Jina per document) and the cross-encoder has diminishing returns past ~20 docs on a small corpus. 15 is a sensible default for 5 recipes, ~50 chunks total.
- **What does the Jina rerank request body look like?** `{"model": "jina-reranker-v2-base-multilingual", "query": "...", "documents": [...], "top_n": ...}`. The `documents` list is plain strings — chunk text, not chunk objects.
- **What does the response look like?** `{"results": [{"index": int, "relevance_score": float}, ...]}`. The `index` is an integer pointing back into the `documents` list you sent. NOT a chunk_id. NOT a global corpus index. Map it back to your `Chunk` objects yourself.
- **What if `JINA_API_KEY` is missing?** Fail loudly. Raise `RuntimeError` with a message that names the key. Same pattern as `_jina_embed` in main.py.
- **Return shape:** `list[tuple[Chunk, float]]` — note this is different from the other retrievers (which return `(chunk_id, float)`). The eval and CLI rely on Chunk objects so they can surface `source` and `text` to the caller.

## Spec contract — read the tests first

`tests/test_main.py` opens with:

```python
from main import (
    Chunk,
    search_hybrid_rerank,
)
```

That import block is your contract. Every name has to exist at module-import time, or `pytest --collect-only` ImportErrors before a single assertion runs. (Same trap from lesson 1 and lesson 2 — by now you know to stub every name first, then fill in bodies.)

The 6 tests are:

1. `test_search_hybrid_rerank_signature` — function exists, accepts `query` and `top_k=5`.
2. `test_search_hybrid_rerank_returns_top_k` — exactly `top_k` items, descending by score.
3. `test_search_hybrid_rerank_returns_chunks` — items are `(Chunk, float)`, not `(str, float)`.
4. `test_search_hybrid_rerank_uses_overfetch` — calls `search_hybrid` with `top_k > 5`. If you don't over-fetch you can't rerank.
5. `test_search_hybrid_rerank_calls_jina_rerank_api` — POSTs to `api.jina.ai/v1/rerank` with `{model, query, documents}` and the right Authorization header.
6. `test_search_hybrid_rerank_raises_without_api_key` — `RuntimeError` (not a 401, not a silent return) when the key is unset.

There's a 7th, `test_search_hybrid_rerank_live_smoke`, that only runs when `JINA_API_KEY` is set. It hits the real endpoint to confirm the wiring works end-to-end.

All 6 spec tests use `unittest.mock` to avoid real network calls — they run with no API keys, no Chroma data, nothing.

## Eval methodology

Two eval sets:

- **`eval_set.json`** (12 questions, copied from lesson 5) — your **regression check**. Hybrid was at ~1.0 MRR here; rerank should not break it. If rerank's MRR dips below hybrid's on this set, you've broken something — likely an off-by-one in the index map, or a `top_n` smaller than `top_k`.
- **`eval_hard.json`** (6 questions, NEW) — the **stress test**. Hybrid will miss several of these. Rerank should rescue a clear majority. Each question carries a `difficulty_reason` field so when you read the per-query results you know which failure mode each one was probing.

Run `python eval.py --hard` and the script prints:
- Per-mode aggregate (recall, precision, MRR, chunk_hit, mean latency).
- Per-query side-by-side (`x` vs `~` vs `✓` for top-1 mismatch / partial / hit, with MRR).
- Per-query latency delta (rerank vs hybrid in ms).
- A "rerank fixed hybrid" section listing the queries where rerank's top-1 was correct but hybrid's wasn't.
- A final PASS/FAIL verdict on the +0.15 MRR target.

## How to run

```bash
cd lesson-06/user-1
pip install -r requirements.txt
cp .env.example .env             # then fill in JINA_API_KEY
                                  # (or rely on the lesson-04/agent-1/.env fallback)

# Confirm tests collect cleanly even before you implement.
python -m pytest tests/ -v --co

# Run tests — they should fail with NotImplementedError until you write the body.
python -m pytest tests/ -v

# Sanity-check the CLI works on each mode (after you implement rerank).
python main.py "how long do I bake the lasagna?" --mode dense
python main.py "how long do I bake the lasagna?" --mode hybrid
python main.py "how long do I bake the lasagna?" --mode rerank

# The full hard eval, all three modes side by side.
python eval.py --hard
```

## Hints (open if stuck)

<details>
<summary>Hint 1 — vague</summary>

Look at how `search_hybrid` over-fetches `top_k * HYBRID_OVERFETCH` from each retriever before fusing. The reranker version has the same shape — over-fetch from a stage-1 retriever, then reorder. The new piece is the API call between "over-fetch" and "return".

</details>

<details>
<summary>Hint 2 — specific</summary>

Reuse `search_hybrid` to get the top-`RERANK_OVERFETCH` candidates as `(chunk_id, score)` tuples. Convert to `Chunk` objects via `_get_chunk_lookup()`. Build `documents = [c.text for c in candidates]`. POST that to the Jina rerank endpoint with the query and `top_n=top_k`. The response gives you `{"results": [{"index": i, "relevance_score": s}, ...]}` — each `index` is into your `documents` list. Map back: `result_chunk = candidates[r["index"]]`.

</details>

<details>
<summary>Hint 3 — pseudo for the exact function</summary>

```
function search_hybrid_rerank(query, top_k):
    require JINA_API_KEY  // else raise RuntimeError

    # Stage 1: over-fetch from hybrid
    candidate_ids := first column of search_hybrid(query, top_k=RERANK_OVERFETCH)
    candidate_chunks := [chunk_lookup[id] for id in candidate_ids]

    # Stage 2: send to Jina reranker
    body := {model, query, documents=[c.text for c in candidate_chunks], top_n=top_k}
    response := POST /v1/rerank with auth header
    raise_for_status

    # Map indices back to Chunk objects, preserving rerank order
    out := []
    for result in response["results"]:
        chunk := candidate_chunks[result["index"]]
        out.append((chunk, result["relevance_score"]))

    return out  // already top_k from top_n on the API side, already sorted
```

That's the whole function. ~12 lines of Python.

</details>

## What "done" looks like

- `python -m pytest tests/ -v` — all 6 spec tests pass. Live smoke test passes if `JINA_API_KEY` is set.
- `python eval.py` (regression set) — rerank MRR is roughly equal to hybrid MRR (both near 1.0). No regression.
- `python eval.py --hard` — the final verdict prints **PASS**: rerank MRR ≥ hybrid MRR + 0.15.
- At least 2 of the 6 hard queries show rerank explicitly fixing hybrid's wrong top-1 (the "fixed" section in the eval output).
- You can articulate, for each fixed query, **why** hybrid failed and **why** the reranker rescued it. The cross-encoder reads `(query, doc)` jointly — that's the whole mechanism. Negation, paraphrase, and "highest/longest/best" comparisons are exactly the shapes a bi-encoder collapses and a cross-encoder can disambiguate.

## Gloss

- **stage-2** — the second pass in a two-stage pipeline. Stage 1 is fast/cheap and casts a wide net; stage 2 is slow/precise and reorders.
- **over-fetch** — pulling more candidates than you'll ultimately return, on purpose, so the next stage has material to work with.
- **cross-encoder** — a model that reads `query` and `doc` together as one input, so the doc's representation is conditioned on the query (and vice versa). Bi-encoders can't do this — they encode each side independently.
- **bi-encoder** — what you've been using since lesson 1: query and doc are embedded separately and compared by cosine. Fast at scale because you precompute doc vectors. Information-poor compared to a cross-encoder because the two sides never see each other.
- **regression check** — re-running an old eval to confirm a new change didn't break anything that used to work. Common in software; even more important in retrieval, where "fixing" hard queries can silently break easy ones.
