# Lesson 5 Challenge — Hybrid Retrieval on the Cooking RAG

## What you're building

Extend the lesson-4 cooking RAG with hybrid retrieval: add BM25 lexical search alongside the existing Jina-v3 dense retrieval, fuse the two ranked lists with Reciprocal Rank Fusion (RRF), and verify *empirically* that hybrid fixes the noodle-soup failure from the lesson-4 hard eval.

In your pre-challenge reasoning you argued that `"how long should the noodle soup base simmer?"` ranked lasagna above miso-ramen because dense embeddings conflate "simmer" across recipes — but "soup" is a lexically unique signal for miso-ramen in this 5-recipe corpus, so BM25 would rescue it and RRF would fuse both retrievers' signals. This challenge is the verification.

## The spec (this is your contract — read the test file)

`tests/test_main.py` opens with:

```python
from main import (
    tokenize,
    search_dense,
    search_bm25,
    reciprocal_rank_fusion,
    search_hybrid,
)
```

That import block IS the contract. If your function signature doesn't match, the tests won't even collect — they'll ImportError before a single assertion runs. (Same pitfall you hit in lesson 1 and lesson 2. By now you know: read the tests first, write the signatures second, fill in the bodies third.)

You implement three functions:

1. **`search_bm25(query: str, top_k: int = 5) -> list[tuple[str, float]]`** — BM25 retrieval over all chunks. Returns `(chunk_id, bm25_score)` descending. The BM25 index must be built once (not per query).

2. **`reciprocal_rank_fusion(ranked_lists: list[list[str]], k: int = 20) -> list[tuple[str, float]]`** — Pure function. Takes a list of ranked chunk-id lists (not `(id, score)` tuples — RRF discards scores). Accumulates `1 / (k + rank)` for each id across all lists. Returns `(chunk_id, fused_score)` descending.

3. **`search_hybrid(query: str, top_k: int = 5, k_rrf: int = 20) -> list[tuple[str, float]]`** — Glue. Calls `search_dense` and `search_bm25`, extracts chunk ids from each, feeds the two lists to `reciprocal_rank_fusion`, truncates to `top_k`.

The rest (corpus loading, chunking, embedding, Chroma ingestion, `tokenize`, `search_dense`) is already scaffolded and working. The challenge is ~30–50 lines of Python total.

Also: if you copy anything from lesson-4/user-1 that this challenge doesn't need, delete it — don't leave dead or commented-out code hanging around.

## How to run

```bash
pip install -r requirements.txt
cp .env.example .env           # then fill in JINA_API_KEY and GROQ_API_KEY
export JINA_API_KEY=...

# One-time: ingest the corpus so Chroma has chunks to BM25 over.
python main.py                 # runs three demo queries side-by-side

# Validate your implementation:
pytest tests/ -v

# Run the full 3-way eval (dense vs bm25 vs hybrid):
python eval.py
```

`pytest tests/ -v` collects cleanly without any API keys — pure-logic tests (tokenize, RRF) run everywhere; Jina/Chroma-dependent tests skip with clear messages.

## The success criterion

1. `pytest tests/ -v` — all tests pass (including `test_rrf_worked_example` and `test_search_hybrid_fixes_noodle_soup_failure`).
2. `python eval.py` — the "Lesson-4 failure queries" breakdown at the bottom shows `hybrid` beating `dense` on the noodle-soup query (MRR goes up, miso-ramen beats lasagna in top-k).
3. You can explain *why* hybrid helped that query. Hint: one word distinguishes miso-ramen from lasagna lexically, and BM25 notices that word even when the embedding collapses the two into "long-simmered thing".

## Hints (click to expand)

<details>
<summary>Hint 1 — BM25 index setup</summary>

`BM25Okapi` wants tokenized input: a list of token-lists, one per document. Build it ONCE, not per query. The `_get_bm25_index()` lazy singleton is already there — it returns `{"ids": [...], "bm25": BM25Okapi, "documents": [...]}`. Use it.

In `search_bm25`: tokenize the query with the existing `tokenize` function, call `index["bm25"].get_scores(tokens)` (returns one score per corpus doc, in corpus order), pair with `index["ids"]`, sort, slice.

</details>

<details>
<summary>Hint 2 — RRF is simpler than it looks</summary>

RRF takes ranked lists, not score-annotated lists. For each doc in each list, sum `1 / (k + rank_position)` where rank_position starts at 1 (NOT 0 — this is the off-by-one trap the worked-example test catches).

A `collections.defaultdict(float)` makes the accumulator a two-line loop. Then `sorted(scores.items(), key=lambda p: p[1], reverse=True)` and return as tuples.

</details>

<details>
<summary>Hint 3 — search_hybrid is just glue</summary>

Three lines. Call `search_dense(query, top_k)`. Call `search_bm25(query, top_k)`. Extract just the chunk ids from each (list comprehension over the tuples). Feed the two id-lists to `reciprocal_rank_fusion(..., k=k_rrf)`. Slice to `top_k`. Done.

</details>

## What this challenge reinforces

- **Hybrid retrieval as a concrete technique.** You saw in lesson 4 that dense-only retrieval broke on three queries (serves-four, raw-egg, noodle-soup). Here you verify which of those hybrid actually rescues and which it doesn't — empirical claims beat theoretical ones.
- **RRF as the "why no calibration" trick.** Dense similarity lives in `[0, 1]`; BM25 scores are unbounded. Normalising them against each other is a rabbit hole. RRF sidesteps the whole problem by using ranks, and it's shockingly competitive with fancy fusion.
- **The spec contract.** The test file's import block is the source of truth for your function signatures. If you only remember one thing from the lesson-1 / lesson-2 feedback: read the imports before you write the code.

## Gloss

**capstone** — the final piece of a structure that locks everything else into place; here, the challenge that ties lesson 5's hybrid concepts together on the lesson-4 corpus.
**scaffold** — the partly-built skeleton you start from: working code you don't need to touch, plus clearly marked stubs where you write.
**contract** — the fixed interface (function names + signatures) that tests and callers depend on; break the contract, everything downstream breaks.
