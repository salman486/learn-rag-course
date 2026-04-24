# Lesson 5 — Hybrid Retrieval (BM25 + Dense + RRF)

A tiny demo that shows WHY hybrid retrieval exists. Three retrievers run against
the same 20-ticket support corpus and the output is printed side-by-side so you
can see exactly where each one wins and loses.

## What this shows

Three queries, three retrievers, three ranked lists per query:

1. **`"ERR_4021 keeps crashing"`** — a rare-token query. The error code
   `ERR_4021` gets shredded by the dense embedder's subword tokenizer
   (literally: broken into smaller pieces like `ER`, `R`, `_`, `40`, `21`)
   and averaged away. BM25 sees the exact string and wins.

2. **`"my app won't start after update"`** — a paraphrased query. No
   distinctive tokens. BM25 chases the surface word "start" into unrelated
   tickets. Dense catches the meaning and wins.

3. **`"ATLAS-7700 freezing on cold boot"`** — a mixed query. SKU is exact
   (BM25 territory) but "cold boot" is a paraphrase of "first boot after
   restart" (dense territory). Neither retriever alone nails it. RRF fusion
   pulls the right ticket to the top.

## How to run

```bash
pip install -r requirements.txt
export JINA_API_KEY=your_key_here   # or drop it in a .env file
python main.py
```

The script:
- loads 20 tickets from `data/tickets.json`
- embeds them with Jina v3 and stores them in a local Chroma collection
  (idempotent — re-runs reuse the existing index)
- builds an in-memory BM25Okapi index
- runs each demo query through all three retrievers and prints three columns

## Files

- `main.py` — the whole pipeline (load, ingest, search, fuse, print)
- `data/tickets.json` — 20 hand-written support tickets with error codes and SKUs
- `requirements.txt` — `chromadb`, `rank-bm25`, `requests`, `python-dotenv`

## New vocabulary (glossed for first-time readers)

- **lexical** — literally "about words." Here: matching on exact characters,
  no understanding of meaning.
- **sparse** — literally "thinly scattered." Here: a vector where most slots
  are zero. A BM25 weight for a single document over the whole vocabulary
  is almost all zeros.
- **dense** — literally "closely packed." Here: every slot has a meaningful
  number. A Jina v3 embedding is 1024 floats, all nonzero.
- **fusion** — literally "melting things together." Here: combining two
  ranked lists into one.
- **reciprocal** — literally "flipped" (1/x). Here: RRF uses 1/(k+rank) so
  rank 1 contributes a big chunk of score and rank 100 contributes nearly
  nothing.
- **corpus** — Latin for "body." Here: the whole set of documents you're
  searching over.
- **recall** — "bringing back to mind." Here: of the relevant documents that
  exist, how many did your retriever actually return?
- **precision** — "being on target." Here: of the documents you returned,
  how many were actually relevant?

## The one-line takeaway

Dense finds meaning. BM25 finds exactness. RRF lets you have both without
having to pick.
