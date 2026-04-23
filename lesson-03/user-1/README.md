# Lesson 3 · User Challenge — FAQ Retrieval with Recursive Chunking + Chroma

## What you're building

A small CLI that answers questions against a real-ish customer-support FAQ.
You chunk the FAQ with a recursive splitter (with overlap), embed each chunk
with Jina, persist them to a Chroma collection, and on every query return the
top-3 chunks with citations (source, position, char range, and a snippet you
can hand to an LLM). Production default: recursive chunking + overlap. You
just learned why.

## Setup

```bash
cd lesson-03/user-1
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export JINA_API_KEY=...   # already in your shell if you followed lessons 1+2
```

## What `main.py` should do

When you run it from the CLI:

- Open or create the persistent Chroma collection at `./faq_data`.
- If the collection is empty, read `data/faq.md`, chunk it, embed all chunks
  in one batch, and add them with full metadata. If it already has rows, skip
  the embed entirely (idempotent — same as lesson 2).
- Take a query string from `argv` (default to something like
  `"how do I cancel my account"` if none is given so the script is runnable
  without args).
- Print the top-3 chunks: score, position, source, and a snippet, formatted as
  readable citations.

## The contract

`test_main.py` opens with this import block:

```python
from main import (
    Chunk,
    COLLECTION_NAME,
    COLLECTION_PATH,
    PARENT_DOC_ID,
    SOURCE_NAME,
    chunk_recursive,
    embed_texts,
    get_or_create_collection,
    ingest_faq,
    query_faq,
)
```

That list IS the spec. If a name is missing or mistyped in `main.py`, every
test fails at collection — same trap as lesson 2's missing
`get_or_create_collection`. Open `test_main.py` first and stub every name
in the import list before writing any logic.

The signatures you must match:

```python
SOURCE_NAME = "faq.md"
PARENT_DOC_ID = "support-faq"
COLLECTION_PATH = "./faq_data"
COLLECTION_NAME = "faq_chunks"

Chunk = namedtuple("Chunk", ["text", "source", "position", "parent_doc_id", "char_range"])

def chunk_recursive(text: str, source: str, parent_doc_id: str,
                    size: int = 500, overlap: int = 80) -> list[Chunk]: ...

def embed_texts(texts: list[str], dimensions: int = 512) -> "np.ndarray": ...

def get_or_create_collection(path: str = COLLECTION_PATH,
                             name: str = COLLECTION_NAME): ...

def ingest_faq(collection, faq_path: str) -> int: ...

def query_faq(collection, query: str, top_k: int = 3) -> list[dict]: ...

def main(): ...   # argparse goes INSIDE this function
```

`query_faq` returns a list of dicts, each with keys
`score`, `text`, `source`, `position`, `char_range`.

## How to run tests

```bash
pytest test_main.py -v
```

Tests that hit Jina are auto-skipped when `JINA_API_KEY` is unset, so you
can run the structural tests (chunking + Chroma) before touching the API.
With `JINA_API_KEY` set, the suite runs end-to-end against the bundled FAQ
in a hermetic temp directory — your real `./faq_data/` is never touched.

## Hints (open in order)

<details>
<summary><b>Hint 1 — vague</b></summary>

Recursive chunking is "try the coarsest separator first, fall back to finer
ones if pieces are still too big." The hierarchy you saw in agent-1 was
`["\n\n", "\n", ". ", " ", ""]` — paragraphs, then lines, then sentences,
then words, then a hard character split as the last resort. Walk it. For each
piece that's still over `size`, recurse with the next-finer separator. Then
greedy-merge adjacent fragments back up so you don't end up with sentence-
sized chunks.

</details>

<details>
<summary><b>Hint 2 — medium</b></summary>

`char_range` is the tricky bookkeeping. Two ways to think about it:

1. **Range of the underlying piece** (before overlap is prepended). After
   you've split into raw pieces, walk a cursor through the original text:
   `start = text.find(piece, cursor); end = start + len(piece); cursor = end`.
   Then prepend the previous piece's tail (`prev[-overlap:]`) onto the chunk
   text, but leave `char_range` as the un-overlapped piece's range.
2. **Range of the overlapped chunk**. Same idea but subtract `overlap` from
   start when `i > 0`.

Either is defensible — pick one and be consistent. The tests check that
ranges are sequential, that the first chunk starts at 0, and that the last
chunk reaches the end of the document.

</details>

<details>
<summary><b>Hint 3 — specific</b></summary>

Skeleton for `chunk_recursive` (fill in the recursive split):

```python
def chunk_recursive(text, source, parent_doc_id, size=500, overlap=80):
    seps = ["\n\n", "\n", ". ", " ", ""]

    def split(s, seps):
        if len(s) <= size:
            return [s]
        for i, sep in enumerate(seps):
            if sep == "":
                return [s[j:j + size] for j in range(0, len(s), size)]
            if sep in s:
                # split, recurse on too-big pieces, then greedy-merge back up
                ...
                return merged
        return [s]

    raw = split(text, seps)

    chunks, cursor = [], 0
    for i, piece in enumerate(raw):
        start = text.find(piece, cursor)
        if start == -1:
            start = cursor
        end = start + len(piece)
        cursor = end
        body = (raw[i - 1][-overlap:] + piece) if i > 0 and overlap > 0 else piece
        chunks.append(Chunk(body, source, i, parent_doc_id, (start, end)))
    return chunks
```

The greedy-merge step is what stops you from getting tons of single-sentence
fragments — after recursing on a too-big piece, glue adjacent pieces back
together up to `size`.

For Chroma metadata: values must be scalars, so flatten `char_range` into
two integer fields (`char_start`, `char_end`) on the way in, and reassemble
the tuple on the way out in `query_faq`.

</details>

## Watch-outs (lessons-1-and-2 callbacks, will save you debugging time)

- `argparse.parse_args()` and any side-effecting code go INSIDE `main()`,
  never at module top. Lesson 1 broke pytest this way.
- `get_or_create_collection`, `chunk_recursive`, `Chunk`, the constants —
  all of them MUST be at module level so `from main import ...` works.
  Lesson 2 broke this way.
- First pass on this scaffold: delete every comment, docstring sentence,
  and `raise NotImplementedError` that isn't yours. Don't keep someone
  else's words around as decoration.
- When something looks empty or wrong, `print(type(x), x)` is your first
  move — not a debugger session. Lesson 2's "raw Chroma dict returned from
  search" was 30 seconds of `print` away.
- Run `pytest test_main.py -v --collect-only` early. If collection fails
  at all, you've broken the import contract — fix that before anything else.

## Stretch goals

- `--top N` flag to control `top_k` from the CLI.
- `--why` flag that prints `char_range` and parent_doc_id for each hit so
  you can verify provenance against the source markdown.
- `--strategy {recursive,semantic}` flag — port the semantic chunker from
  agent-1 and compare side-by-side on the same query. (Reminder of the
  Vecta + Vectara findings: recursive usually wins.)
- Write a tiny eval set: 5-10 (query, expected substring) pairs in a JSON
  file. Loop them through `query_faq` and print pass/fail. This is what
  "evals" looks like at the smallest possible scale.

## Done when

- [ ] `pytest test_main.py -v` passes with `JINA_API_KEY` set (skipped tests
      run and pass; un-skipped tests run and pass).
- [ ] `python3 main.py "how do I cancel my account"` returns 3 cited chunks.
- [ ] Each printed hit shows score, position, source, and a snippet.
- [ ] Re-running the script does not re-embed (you should see the second run
      finish in well under a second once the collection is populated).
