# personal-notes-search

## Goal

Build a CLI for your own "second brain" — a tiny personal notes database you can search by meaning. You get 15 pre-written notes (in `main.py`), each tagged with one or two topic tags (family, work, health, learning, finance, etc.). You ingest them once into a persistent Chroma collection, then search them by natural-language query — optionally narrowed to a specific tag. This reuses everything from lesson 2 (Chroma, HNSW, metadata filters, persistence) plus lesson 1 (Jina embeddings, batching), and adds one subtle wrinkle: tags come as a *list* per note, and Chroma metadata values must be scalars. You'll have to make a small design decision about how to store them.

## Requirements

Build these four functions in `main.py`. Signatures matter — `test_notes.py` imports them by name.

- `embed_texts(texts: list[str], dimensions: int = 512) -> np.ndarray` — Jina v3 HTTP call (copy from `lesson-02/agent-1/main.py`).
- `get_or_create_collection(name: str = "notes") -> Collection` — uses `chromadb.PersistentClient(path="./notes_data")` and configures `hnsw:space=cosine`. The `name` parameter lets tests use an isolated collection.
- `ingest_notes(collection, notes: list[tuple[str, list[str]]]) -> None` — **idempotent**. If the collection already has rows, return immediately. Otherwise embed all notes in one batch and add them.
- `search_notes(collection, query: str, tag: str | None = None, top_k: int = 3) -> list[tuple[str, list[str], float]]` — returns `(text, tags, distance)` tuples sorted ascending by distance (closest first). When `tag` is provided, filter to notes whose tags include that value.

Plus:

- `main()` uses `argparse` **inside the function** (not at module scope). Args: positional `query`, optional `--tag`, optional `--top` (default 3).
- If `JINA_API_KEY` is not set, print a helpful message and `sys.exit(0)` before hitting the API.
- Print results using cosine **similarity** — `similarity = 1 - distance`. This is the flip from lesson 2; don't show the raw distance to the user.

## How to run it

```bash
cd lesson-02/user-1
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export JINA_API_KEY=...   # already in your shell if you followed lesson 1

# First run — ingests the 15 notes (you'll see embedding happen).
python main.py "what should I do this weekend"

# Second run — should load the existing collection and skip re-embedding.
python main.py "remind me about work stuff" --tag work

# Narrow to health notes only.
python main.py "body and fitness" --tag health --top 5
```

Run the tests once your code compiles:

```bash
pytest test_notes.py -v
```

`test_notes.py` uses a separate collection name (`notes_test`) inside the same `./notes_data` directory, and cleans itself up. Your real `notes` collection is untouched.

## Hints

<details>
<summary><b>Hint 1 — vague</b></summary>

You've seen every Chroma mechanic you need in `lesson-02/agent-1/main.py`. The one new wrinkle is that each note has a *list* of tags, but Chroma's metadata values must be **scalars** (string, number, or boolean) — not lists. Figure out how to represent the tags so you can still filter by a single tag value later.

</details>

<details>
<summary><b>Hint 2 — medium</b></summary>

Shape your code like `agent-1`:

1. `embed_texts` — copy it verbatim.
2. `get_or_create_collection(name)` — `PersistentClient(path="./notes_data")` + `client.get_or_create_collection(name, metadata={"hnsw:space": "cosine"})`.
3. `ingest_notes(collection, notes)` — early return if `collection.count() > 0`. Otherwise batch-embed all note texts in **one** `embed_texts` call, then `collection.add(ids=..., documents=..., embeddings=..., metadatas=[...])`. Build the metadata dict per note so your chosen tag representation is filterable.
4. `search_notes(collection, query, tag, top_k)` — embed the query, call `collection.query(query_embeddings=[...], n_results=top_k, where=<filter or None>)`, zip the returned documents / metadatas / distances into tuples, parse tags back out of whatever form you stored them in, return sorted ascending by distance.

</details>

<details>
<summary><b>Hint 3 — specific</b></summary>

Cleanest option for a 15-row dataset: join tags into a comma-separated string and use Chroma's `$contains` operator on that field.

- Store: `metadatas=[{"tags": ",".join(tags)} for _text, tags in notes]` (stick commas on both ends if you want to dodge substring false positives — `",family,personal,"` — then filter with the tag wrapped in commas too).
- Filter: `where={"tags": {"$contains": tag}}` when a tag is provided, `where=None` otherwise.
- On the way out of `search_notes`, split the stored string back into a list for the return tuple.

Trade-off: naive `$contains` can false-positive if one tag name is a substring of another (e.g. `"ml"` matches `"ml-ops"`). For a personal notes set with curated tags, that's fine. The production-grade alternative is one boolean column per tag value (`{"tag_family": True, ...}`) — filterable with `where={"tag_family": True}` and no substring risk, but it scales poorly if tag values are unbounded.

</details>

## Stretch goals

- `--show-distance` flag that prints both cosine similarity *and* raw distance side by side. Good for building intuition around the flip.
- `--list-tags` flag that reads every row with `collection.get()`, collects unique tag values from metadata, and prints them sorted.
- Read notes from a `notes.txt` file (one note per line, tags after a `|` delimiter) instead of the hardcoded `NOTES` list. Lets you grow the dataset without editing code.
- `--why` flag that runs the query once per unique tag in the collection and prints the top-k for each tag-filtered slice, so you can see how the ranking shifts across subsets.
