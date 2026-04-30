# Lesson 8 — Advanced Chunking, Side by Side

Four strategies, four Chroma collections, one corpus. Same queries against each so the failure-rate delta is visible.

## What this project teaches

Naive recursive chunking strips meaning when a paragraph relies on prior context — pronouns ("it", "this method"), missing antecedents, section headers buried two paragraphs up. The chunk by itself doesn't say what it's *about*.

Three fixes, at three different cost / latency points:

| strategy   | one-line idea                                                                                       | needs an LLM? | cost shape                          |
|------------|-----------------------------------------------------------------------------------------------------|---------------|-------------------------------------|
| naive      | recursive splitter, embed what you got                                                              | no            | 1× embed per chunk                  |
| contextual | LLM writes a 50–100 token "where this chunk sits" blurb; prepend before embed/BM25                 | yes (1 / chunk) | $1 / M doc tokens with prompt cache |
| parent     | small child chunks for matching, larger parent chunks for the LLM at generation time                | no            | 2× embed (children + parents)       |
| late       | one Jina v3 call with `late_chunking=true` — chunks pre-split + each vector knows the full document | no            | 1× long-context embed per doc       |

## The corpus

Two corpora, deliberately different shapes:

- **`data/recipes/`** — 5 recipe markdowns (copied from lesson 7). Each recipe is mostly self-contained, so naive chunking already does OK here.
- **`data/techniques/`** — 4 cooking-technique articles (Maillard reaction, emulsification, bechamel/roux, pasta water). Each article relies heavily on anaphora — paragraph 4 will start with "this browning happens at..." without ever naming the topic. **This is where naive chunking bites.**

## Layout

```
lesson-08/agent-1/
├── retrieval.py        # Document/Chunk dataclasses, Jina embed helpers, Chroma + BM25 primitives
├── chunking_v2.py      # the four strategies + index_with_strategy() dispatch
├── main.py             # CLI: --strategy ... --query "..."
├── eval.py             # runs all four over both eval sets, prints comparison table
├── eval_anaphora.json  # 7 queries on the technique corpus, designed to fail naive
├── data/
│   ├── recipes/        # copy of lesson-07 corpus
│   └── techniques/     # the new anaphora-heavy articles
├── chroma_data_naive/      # auto-built, idempotent
├── chroma_data_contextual/ # auto-built, idempotent (slowest — one LLM call per chunk)
├── chroma_data_parent/     # auto-built, idempotent
└── chroma_data_late/       # auto-built, idempotent
```

## Run it

```bash
# one-time install
pip install -r requirements.txt

# point a query at one strategy
python3 main.py --strategy naive      --query "at what temperature does the Maillard reaction kick in for steak crust?"
python3 main.py --strategy contextual --query "at what temperature does this browning happen?"
python3 main.py --strategy parent     --query "why does mayonnaise break?"
python3 main.py --strategy late       --query "what holds the suspension together?"

# full side-by-side eval
python3 eval.py
```

`eval.py` builds all four indexes (idempotent — already-built collections are skipped), then runs both eval sets and prints two tables:

1. **Aggregate** — `doc_hit@5`, `MRR`, `chunk_hit@5`, `mean_latency_ms` per strategy
2. **Per-question recovery** — exactly which queries each strategy got right or wrong

## Notes on the contextual strategy

Anthropic published this in September 2024 ([news post](https://www.anthropic.com/news/contextual-retrieval)). The mechanic is:

1. For each chunk, send the LLM the whole document + the chunk
2. LLM writes a short blurb describing where this chunk sits inside that document
3. Prepend the blurb to the chunk before embedding AND before BM25 indexing

The expensive part is "send the whole document N times, once per chunk." Anthropic's prompt caching makes this affordable: cache-write 1.25× input price, cache-read 0.10× — a 90% discount on the doc text after the first call. With Claude Haiku that lands at roughly **$1 per million doc tokens** at corpus scale.

This project uses **Groq Llama-3.1-8B-instant** as the context-generation LLM because that's the API key the rest of the track uses. Groq has automatic prefix caching too. On 9 docs × ~10 chunks the cost is negligible regardless of caching — the caching distinction matters at production scale (200-page books, 8K chunks per doc), not on a teaching corpus.

The generated contexts are saved to `.context_cache.json` so re-runs are free.

## Notes on parent-doc retrieval

Two collections behind one CLI:

- `parent_children` — small chunks (~300 chars). The dense index. **What we search.**
- `parent_parents` — larger chunks (~1500 chars). **What we hand the LLM.**

At query time, dense-search the children, dedup parent IDs, return parents. The child gives you the precise hit; the parent gives the LLM enough surrounding text to actually answer.

## Notes on late chunking

Jina v3's API supports `late_chunking=true`. We pre-split each document into chunks and pass them as a list — the embedder runs full-document attention across every chunk before mean-pooling per chunk. Each chunk's vector knows the *whole document's* context, even though it represents only its own slice.

No LLM, no extra calls — but bounded by Jina v3's 8K-token context window. Documents over 8K tokens fall back to per-segment late-chunking (we don't hit that limit on this corpus).

Paper: [arXiv 2409.04701 — *Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models*](https://arxiv.org/abs/2409.04701)

## Production matrix

| corpus shape                                                | first thing to try   |
|-------------------------------------------------------------|----------------------|
| dense reference docs, anaphora everywhere, you have an LLM budget | **contextual** |
| hierarchical text — legal, technical specs, books with chapters/sections | **parent-doc**       |
| small-medium docs that fit 8K tokens; want zero LLM cost; technical/legal where context-loss is fatal | **late**             |
| tiny self-contained chunks (FAQ items, support tickets), simple corpora, prototypes | **naive (don't over-engineer)** |
