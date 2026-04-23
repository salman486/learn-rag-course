# Challenge — find-my-snack

## Goal

Build a tiny semantic search over snacks. The user types a craving (`"something crunchy and spicy"`, `"creamy and sweet"`, `"earthy and healthy"`) and your script returns the top 3 matching snacks with similarity scores. It's lesson 1 in miniature — embeddings, cosine similarity, ranking — but this time *you* wire it up from scratch.

## Requirements

Done looks like this:

- [ ] `embed(texts, dimensions)` — calls Jina v3 with `dimensions=512` (Matryoshka), returns a numpy matrix of shape `(N, 512)`.
- [ ] `cosine_sim(a, b)` — takes two 1D vectors, returns a float.
- [ ] `find_top_snacks(query: str, snacks: list[str], top_k: int = 3) -> list[tuple[str, float]]` — returns a list of `(snack, score)` tuples sorted by score **descending**.
- [ ] `main()` — prompts with `input("What are you craving? ")`, calls `find_top_snacks`, and prints the top 3 with formatted scores.
- [ ] **Batch** the embedding call — embed `[query] + snacks` in **one** API request. No per-item loops hitting the API.
- [ ] **Graceful exit** if `JINA_API_KEY` is missing — print a helpful message, don't crash.

## How to run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export JINA_API_KEY=jina_...
python3 main.py
```

Then type a craving and see what comes back.

## Self-check with tests

```bash
pip install pytest
python3 -m pytest test_snacks.py -v
```

Tests will fail until you've implemented `find_top_snacks`. They pass when sweet queries rank sweet snacks in the top 3, spicy queries rank spicy snacks, and output is properly sorted.

## Progressive hints

<details>
<summary>Hint 1 — I'm stuck starting</summary>

Look at `lesson-01/agent-1/main.py`. You've already seen every piece you need — `embed`, `cosine_sim`, ranking. The only new thing is reading a user query with `input()` and slicing the embedding matrix so the query vector is separate from the snack vectors.

</details>

<details>
<summary>Hint 2 — I need a structure</summary>

Four functions, in this order:

1. `embed(texts, dimensions)` — takes a list of strings + int, returns numpy array of shape `(N, dimensions)`.
2. `cosine_sim(a, b)` — two 1D vectors → float. One line with `np.dot` and `np.linalg.norm`.
3. `find_top_snacks(query, snacks, top_k=3)` — bundle `[query] + snacks` into one `embed()` call, peel off index 0 as the query vector, compute cosine similarity between query and each snack vector, sort descending, return top-k as `(snack_text, score)` tuples.
4. `main()` — check for `JINA_API_KEY`, prompt the user, call `find_top_snacks`, print each result like `1. [0.742] Spicy Sichuan peanuts — ...`.

</details>

<details>
<summary>Hint 3 — Show me the Jina API shape</summary>

```
POST https://api.jina.ai/v1/embeddings
Headers: {"Authorization": f"Bearer {JINA_API_KEY}", "Content-Type": "application/json"}
JSON body: {"model": "jina-embeddings-v3", "input": texts, "dimensions": dimensions}
```

Response: `{"data": [{"embedding": [...]}, {"embedding": [...]}, ...]}`. The order matches your input order, so if you sent `[query, snack_0, snack_1, ...]`, index 0 is the query and the rest are snacks.

You can copy the `embed()` function pattern from `lesson-01/agent-1/main.py` — that's totally fine for this challenge. The goal is to glue the pieces together, not to retype them from memory.

</details>

## Stretch goals

Once it works, try these:

- **Low-confidence fallback** — if the top score is `< 0.3`, print `"Hmm, none of our snacks match that — try a different craving."`
- **Configurable top_k** — accept `--top 5` from the command line (hello `sys.argv` or `argparse`).
- **`--why` debug flag** — show the cosine similarity against *every* snack, not just the top-k. Useful when a ranking surprises you.
- **External snack list** — load `SNACKS` from a `snacks.txt` file so you can experiment with different menus.
