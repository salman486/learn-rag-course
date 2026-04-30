# Lesson 8 — user-1: Contextual Retrieval on Support Tickets

## The challenge

Apply Anthropic's contextual retrieval to a 35-ticket support corpus. For each ticket, generate a one-sentence LLM blurb encoding `(product_area, customer_tier, resolution_status)` and prepend it to the ticket text before embedding AND BM25 indexing. Re-eval against a baseline (lesson-6 hybrid+rerank). Beat the baseline by at least **20% relative reduction in retrieval failure rate** on a 30-query eval set.

## What you have

- `data/tickets.json` — 35 support tickets, copied from lesson 7. Schema: `id, title, body, category, tier, status, date, error_code, sku`.
- `data/eval_contextual.json` — 30 queries. **7 are flagged `depends_on_context: true`** — these queries reference information (tier / status / "ongoing" / "open") that the ticket *body* doesn't contain. They're the ones contextual retrieval is *supposed* to fix.
- `retrieval.py` — dense + BM25 + RRF + hybrid + Jina rerank primitives, parameterized by Chroma path so baseline + contextual indexes coexist on disk.
- `eval.py` — runs both pipelines, prints aggregate + anaphora-subset + per-question recovery tables, writes `eval_output.json`.
- `main.py` — CLI smoke test for either pipeline.
- `tests/test_contextual.py` — pytest contract tests for the four functions you implement.
- `contextual.py` — **YOUR FILE TO IMPLEMENT.** Four TODOs.

## What you implement (four things, in `contextual.py`)

1. **`CONTEXTUAL_PROMPT`** — the prompt template. Anthropic-style: wrap the ticket in `<ticket>...</ticket>`, tell the model to output ONLY the blurb (no preamble), constrain to one sentence naming product area + tier + status. Use a `{ticket}` (or similar) placeholder for `str.format()`.
2. **`generate_context(ticket)`** — one Groq call per ticket. Returns `(blurb, usage_dict)`.
3. **`build_contextual_documents(tickets)`** — for every ticket, get-or-generate the blurb (with disk caching via `_load_cache` / `_save_cache`), prepend `[CONTEXT]\n\n[TICKET TEXT]`, return four parallel structures `(ids, documents, metadatas, total_usage)` ready for `retrieval.ingest`.
4. **`index_contextual(tickets)`** — idempotent: if the contextual collection has `count() > 0`, return it; otherwise build documents and ingest. Returns the collection.

The helpers `_groq_chat`, `_load_cache`, `_save_cache` are already implemented for you. So is the rate-limit retry logic.

## Run

```bash
# one-time
pip install -r requirements.txt

# smoke test the baseline (no LLM cost)
python3 main.py --mode baseline --query "open enterprise webhook issue"

# smoke test contextual (only after you implement contextual.py — first run hits Groq once per ticket; subsequent runs are free thanks to the disk cache)
python3 main.py --mode contextual --query "starter user can't install on macOS"

# the spec test — runs both pipelines and prints the full comparison + per-question recovery
python3 eval.py

# unit tests
python3 -m pytest tests/ -q
```

## Pass criteria

| metric | target |
|---|---|
| Tests in `tests/test_contextual.py` pass | required |
| `eval.py` shows **≥20% relative reduction in retrieval failure rate** for contextual vs baseline | required |
| Bonus: print indexing cost in tokens + estimate $/M-tokens (use the `usage` dict from `_groq_chat`) | optional |

`eval.py` prints a PASS/FAIL line at the end of the headline table.

## Hints

<details>
<summary><strong>Hint 1 — vague</strong></summary>

Anthropic's published prompt for contextual retrieval is in `lesson-08/agent-1/chunking_v2.py` as `CONTEXTUAL_PROMPT`. Adapt the *shape* — XML tags, "answer ONLY with..." — but you only need ticket-level context here, not full-document context (each ticket is small). One sentence is the target.

</details>

<details>
<summary><strong>Hint 2 — more specific</strong></summary>

For `build_contextual_documents`, the loop should:
1. Load the disk cache once at the top.
2. For each ticket: if its id is in cache, reuse the cached blurb; otherwise call `generate_context()` and save the blurb back to cache *every few tickets* so partial progress survives a 429 storm.
3. Build the prepended document as `f"{blurb}\n\n{ticket['text']}"`.
4. Build metadata with `ticket_metadata(t, extra={"prepended_context": blurb, "original_text": t["text"]})`.
5. Sum the `usage` dicts across all `_groq_chat` calls and return the totals.

</details>

<details>
<summary><strong>Hint 3 — almost the answer</strong></summary>

`generate_context` skeleton:
```python
def generate_context(ticket: dict) -> tuple[str, dict]:
    prompt = CONTEXTUAL_PROMPT.format(ticket=ticket["text"])  # or pass individual fields
    blurb, usage = _groq_chat(prompt, temperature=0.0)
    return blurb.strip(), usage
```

`index_contextual` skeleton:
```python
def index_contextual(tickets: list[dict]):
    collection = get_or_create_collection(CONTEXTUAL_PATH, CONTEXTUAL_COLLECTION)
    if collection.count() > 0:
        return collection
    ids, documents, metadatas, total_usage = build_contextual_documents(tickets)
    print(f"[contextual] indexing cost: {total_usage}")
    ingest(collection, ids, documents, metadatas)
    return collection
```

</details>

## Cost reality check

35 tickets × ~250 tokens per ticket as input + ~100 tokens output = ~12k total tokens for the full corpus. On free-tier Groq this is well under the daily token budget. Cached to disk; re-runs cost zero.

In production this technique scales via Anthropic prompt caching: cache-write the system prompt + corpus-style guidance once, cache-read on every ticket call at 0.10× price. We're using Groq to keep the lesson cost-free; the technique is identical.

## Watch out for

- **Test contract:** the `documents` strings MUST end with the original ticket text — context goes FIRST, ticket SECOND. Tests verify this.
- **Idempotency:** `index_contextual` must check `collection.count() > 0` BEFORE running any LLM calls. The test `test_index_contextual_is_idempotent` will hammer this.
- **Disk cache:** save it every 5-10 tickets, not just at the end. If Groq 429s mid-run, you don't want to lose 25 contexts.
- **Don't fan-out aggressively.** The `_groq_chat` helper handles 429 backoff but max-workers=1 (sequential) is fine for 35 tickets — that's <60 seconds.

When you're done, run `python3 eval.py` and tell me the failure-rate delta. We'll discuss whether the technique earned its cost on this corpus.
