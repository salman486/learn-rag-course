# Lesson 3 · Chunking That Doesn't Destroy Meaning

Compares three chunking strategies — fixed-size, recursive with overlap, and
semantic — on a real Paul Graham essay ("Cities and Ambition"). Embeds every
chunk with Jina, runs one query against all three, and prints the top-3 hits
side-by-side so you can judge which strategy retrieved the most useful context.

## Run

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export JINA_API_KEY=...
python3 main.py
```

## What to expect

- Three chunkers run on the same essay, each with a different size distribution.
- One Jina batch per strategy + one for the query (semantic chunking adds one
  more batch — a sentence-by-sentence embed used to find topic boundaries).
- For the query `"what makes a city ambitious"`, the script prints the top-3
  chunks per strategy with cosine scores and chunk metadata (`strategy`,
  `position`, `char_range`).
- A short closing block summarizes the 2026 benchmark finding: recursive
  usually wins on real documents.

No data is persisted — this lesson is about *comparing* chunkers, not
indexing. Re-run any time to re-embed.
