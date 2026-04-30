# Lesson 7 Challenge — Self-Query Layer on Support Tickets

Build a self-query layer: given a free-text query like `"billing issues from enterprise customers last quarter"`, an LLM extracts a Chroma `where` filter PLUS a cleaned semantic query. The pipeline becomes:

```
extract_filter  →  hybrid+rerank with where=filter  →  top-K
```

Filtering removes irrelevant candidates from the hybrid search window BEFORE retrieval ranks them — so on a 30-ticket corpus where 8 are billing-related, the dense retriever competes only over those 8 instead of all 30. Recall lifts on every query that contains a filterable hint.

## What's already done (scaffolded)

- `data/tickets.json` — 30 support tickets with rich metadata (category/tier/status/date/error_code/sku)
- `retrieval.py` — full hybrid+rerank pipeline from lesson 6, with `where=` plumbed through dense, BM25, and rerank
- `tests/test_main.py` — the spec contract (open this FIRST)
- `eval_self_query.json` — 25-query held-out set (23 with filters, 1 zero-result abstention check, 2 pure semantic)
- `eval.py` is missing — write it last after `self_query.py` works (skeleton: import `_scratch_eval.py` for inspiration if needed, but the eval is YOURS too)

## What you implement

Two functions in `self_query.py`:

```python
extract_filter(query) -> SelfQueryResult
search_with_self_query(query, top_k=5) -> (list[Chunk], SelfQueryResult)
```

The `SelfQueryResult` dataclass is already defined. The novel work is **prompt design for structured extraction** — the LLM must emit a JSON object the pipeline can hand directly to Chroma's `where`.

## The corpus metadata schema

Every ticket in `data/tickets.json` has these metadata fields. Your prompt must teach the LLM about them:

| Field | Type | Allowed values |
|---|---|---|
| `category` | str | `billing`, `technical`, `feature_request`, `account`, `integration` |
| `tier` | str | `enterprise`, `business`, `starter`, `free` |
| `status` | str | `open`, `pending`, `resolved` |
| `date` | **int YYYYMMDD** | e.g. `20260325` (NOT `"2026-03-25"`) |
| `error_code` | str | e.g. `"ERR_4021"` or `""` |
| `sku` | str | `NIMBUS-4012`, `ATLAS-7700`, `PHOENIX-X1`, or `""` |

**Date is the only gotcha.** Chroma requires `$gte`/`$lte` operands to be numeric, not strings. So dates are stored as int `YYYYMMDD` (like `20260325` for March 25, 2026). Sortable as integers, comparable with `$gte`/`$lte`. Your LLM prompt MUST emit int dates, not ISO strings.

## Chroma `where` syntax cheat sheet

You don't need to look outside this folder. Here's the full operator surface you'll use:

```python
# Single condition
{"category": {"$eq": "billing"}}
{"category": {"$ne": "billing"}}
{"date": {"$gte": 20260101}}        # int, NOT string
{"date": {"$lte": 20260331}}
{"sku": {"$in": ["ATLAS-7700", "PHOENIX-X1"]}}

# Multiple conditions — wrap in $and (REQUIRED for 2+)
{"$and": [
    {"category": {"$eq": "billing"}},
    {"tier": {"$eq": "enterprise"}}
]}

# Date range — two clauses inside $and
{"$and": [
    {"date": {"$gte": 20260101}},
    {"date": {"$lte": 20260331}}
]}
```

**Common mistake:** putting two operators on the same key in one dict (`{"date": {"$gte": ..., "$lte": ...}}`) — Chroma rejects this. Always split into `$and`.

## The eval target

Run `eval.py` (your implementation) which compares two pipelines on the 25-query eval set:

| Pipeline | Description |
|---|---|
| **Baseline** | Lesson 6 `hybrid + rerank` — no filter |
| **Self-query** | Your `search_with_self_query` |

Targets to call this "passing":
- **Recall@5 lift ≥ +0.15** over baseline (the spec's main bar)
- **Filter extraction accuracy ≥ 70%** (LLM extracts the right filter shape on at least 18/25 queries)
- **Abstention check = True** (the zero-result query returns `[]`, NOT a silent fallback)

## Today's date

Hard-code `TODAY = date(2026, 4, 26)` in your LLM prompt. Date phrases like "last month" / "this quarter" / "since April" must resolve relative to today. The LLM cannot guess the date — you have to tell it.

## Hints (open as needed)

<details>
<summary><strong>Hint 1 — Prompt structure</strong></summary>

Use Groq's structured-output mode: pass `response_format={"type": "json_object"}` so you get JSON back deterministically. Your prompt should instruct the LLM to emit:

```json
{
  "where_filter": <object or null>,
  "semantic_query": <stripped query>,
  "reasoning": <one-line explanation>
}
```

Then `json.loads` the response and pass it to the dataclass. No string parsing, no regex.

</details>

<details>
<summary><strong>Hint 2 — Stripping the semantic query</strong></summary>

The LLM has two jobs in one call:
1. Extract a structured filter.
2. Clean the user's query so the *remaining* words are pure semantic.

For `"billing issues from enterprise customers last quarter"`:
- Filter captures: category=billing, tier=enterprise, date $gte 20260101 AND $lte 20260331
- Stripped semantic_query: `"issues"` (the only word with semantic content the filter didn't capture)

If the entire query was metadata (e.g., `"feature requests from free tier users"` after stripping → empty string), pass an empty string OR fall back to the original query — your call. The hybrid retriever needs SOMETHING to embed; an empty query would crash.

</details>

<details>
<summary><strong>Hint 3 — Abstention</strong></summary>

The most subtle requirement: when the LLM extracts a filter that matches ZERO docs in Chroma, return `([], result)`, NOT a silent retry without the filter.

Why? If the user asked "billing issues from free tier customers" and there are no such tickets, returning *any* tickets is a wrong answer. Better to return empty + the filter (so the caller can see what happened) than to return semantically-similar-but-irrelevant tickets.

Easiest implementation: before running hybrid+rerank, do a cheap `collection.get(where=filter, include=[])`. If the returned `ids` list is empty, abstain.

</details>

## Run

```bash
# Setup
pip install -r requirements.txt

# Put API keys in ./.env (or fall back to lesson-04/agent-1/.env or lesson-06/agent-1/.env)
export JINA_API_KEY=...
export GROQ_API_KEY=...

# CLI smoke test (after you implement)
python main.py --query "billing issues from enterprise customers"

# Tests (most run on mocks, no API keys needed)
pytest tests/ -v

# Eval (after you implement)
python eval.py
```

## Pseudo-then-code workflow

You've used this pattern across lessons 3-6. Same here. Open `tests/test_main.py` first to lock the contract, then sketch pseudo-code for `extract_filter`'s prompt structure (system prompt + user prompt + JSON schema) and `search_with_self_query`'s pipeline (extract → check abstention → hybrid+rerank → hydrate). I'll convert to Python when you're ready.

## Gloss

- **self-query** — a query that "queries itself" by extracting structured intent before searching. The LLM looks at the query and pulls out filterable fields, leaving a cleaner semantic remainder.
- **abstention** — choosing to return nothing rather than return something wrong. Borrowed from voting (abstaining = declining to vote either way). *Here*: when the filter eliminates all candidates, returning empty is honest; returning unfiltered results is misleading.
- **structured extraction** — getting the LLM to produce machine-parseable output (JSON, XML, function calls) instead of free text. The opposite of "summarize this" is "extract these fields into JSON".
- **gotcha** — an unexpected pitfall, often a quirk that bites you on first encounter. *Here*: Chroma's int-date requirement is a gotcha because dates *seem* like they should work as strings.
