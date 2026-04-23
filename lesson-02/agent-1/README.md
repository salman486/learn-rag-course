# Lesson 2 · Your First Vector Store — Chroma and Persistent Retrieval

Builds a persistent Chroma collection of 30 short animal paragraphs tagged with
`category` and `habitat` metadata, then runs 4 semantic queries (some with
metadata filters) and prints the top-3 results for each.

## Run

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export JINA_API_KEY=...
python3 main.py
```

## What to expect

- **First run:** prints `Fresh collection — embedding + adding 30 animals...`,
  makes one Jina API call, writes to `./chroma_data/`, runs the 4 queries.
- **Second run:** prints `Loaded existing collection with 30 documents — skipping ingestion.`,
  makes zero Jina calls, runs the same queries in milliseconds. That's the
  punchline: embed once, query forever.

Delete `./chroma_data/` to start over.
