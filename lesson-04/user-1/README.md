# Lesson 4 Challenge — Cooking-Assistant RAG

## What this is

Build an end-to-end RAG pipeline over 5 hand-written recipe markdown files. Same stack as lesson-04/agent-1 (Jina v3 embeddings + Chroma + Groq/Llama 3.3 70B), different corpus — your job is to apply the pattern on your own.

## Spec contract

Open `tests/test_main.py` first. The `from main import (...)` list at the top of that file is your contract. Every function listed there must exist at module level in `main.py` with the signature described in its docstring. The recommended flow: write each function as a `pass` (or leave the `NotImplementedError` in place), run `pytest tests/`, and let the failing tests drive you from the top of the file down.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# fill in .env:
#   JINA_API_KEY=...   (from jina.ai)
#   GROQ_API_KEY=...   (free, from console.groq.com, no credit card)
```

## Requirements checklist

Module-level functions in `main.py` (the test file imports all of these):

- [ ] `load_recipes(recipes_dir)` — read `data/recipes/*.md` into `{recipe_id, source, text}` dicts
- [ ] `chunk_recursive(text, chunk_size, overlap, separators)` — recursive char chunking with overlap
- [ ] `embed_passages(texts)` — Jina v3, `task="retrieval.passage"`
- [ ] `embed_query(query)` — Jina v3, `task="retrieval.query"`
- [ ] `get_or_create_collection(path, name)` — Chroma PersistentClient, cosine space
- [ ] `ingest(collection, recipes)` — chunk + embed + add, idempotent, returns chunks added
- [ ] `retrieve(collection, query, k)` — top-k hits with `{text, source, recipe_id, chunk_index, distance, similarity}`
- [ ] `build_prompt(query, retrieved)` — sandwich: system rules + numbered sources + question + reminder
- [ ] `generate(system_prompt, user_prompt, model, temperature)` — Groq chat completion
- [ ] `answer(query, collection, k)` — orchestrator, returns `{answer, sources, retrieved}`
- [ ] `render(result)` — pretty-print with `Sources (cited)` block or fallback on no markers
- [ ] `main()` — argparse-driven CLI, all setup inside the function

And in `eval.py`:

- [ ] `evaluate(collection, eval_set, k)` — per-question recall + hit, abstention flagged separately

## Run

```bash
python main.py "how long do I bake lasagna?"
python main.py "how many cookies does this recipe make?" --show-context
python main.py "how do I make a pecan pie?"              # should refuse
```

Flags:
- `--k INT` — change top-k (default 5)
- `--show-context` — print retrieved chunks before the answer

## Eval

```bash
python eval.py              # recall@5 + hit@5 over 10 questions
python eval.py --k 10       # same metrics at a wider window
```

The golden set lives in `eval_set.json`: 9 scored questions + 1 abstention probe (empty `expected_recipe_ids`). Scored questions split across easy (direct match), medium (paraphrased), and hard (cross-recipe lookup).

## Test

```bash
pytest tests/ -q
```

The first 6 tests run offline and just need your code to exist. Tests 7 and 8 hit the network and auto-skip when `JINA_API_KEY` / `GROQ_API_KEY` are unset.

## Hints

<details>
<summary>Hint 1 (vague)</summary>

Remember the sandwich pattern: system prompt carries the rules (grounding, citation, abstention, conciseness, no-invention); user prompt carries the numbered sources block, then the question, then a short reminder of the rules. `lesson-04/agent-1/main.py` is there if you want to see one working shape — but build it yourself first.

</details>

<details>
<summary>Hint 2 (medium)</summary>

The abstention string needs to be copied EXACTLY: `I don't know based on the provided context.` (period included). Tests assert on that substring. And `render()` decides between the cited block and the fallback by the **presence or absence of `[n]` markers** — not by whether the answer looks like a refusal. Use a regex like `r"\[(\d+)\]"`.

</details>

<details>
<summary>Hint 3 (specific)</summary>

`chunk_recursive` is the same function you wrote in lesson-03/user-1. Copy it directly — do not rebuild it. Likewise, `load_recipes` is just a `pathlib.Path` glob plus a list comprehension. Save your time and attention for the prompt construction and the `render()` / `answer()` wiring, which is where the interesting design decisions are.

</details>

## Stretch goals

1. Add an `--audit` flag to `main.py` that prints retrieval diagnostics per query: similarity, source, chunk_index, char_range for each top-k hit.
2. Extend `eval.py` to compute `precision@k` alongside `recall@k` (requires thinking about what "relevant" means when you have multiple chunks per recipe).
3. Add structure-aware chunking: split on markdown headers (`##`) first, then pass each section to `chunk_recursive` as a second pass. Compare eval numbers before/after.

## Done when

- All 8 pytest tests pass (with `JINA_API_KEY` + `GROQ_API_KEY` set).
- `python eval.py` reports aggregate `recall@5 >= 0.70`.
- The abstention query (`python main.py "how do I make a pecan pie?"`) returns the exact refusal string `I don't know based on the provided context.` and the render falls back to listing all retrieved chunks.
