"""Self-query layer — YOUR work.

The contract is in tests/test_main.py. Open it BEFORE writing code.

Module surface (these names must exist at import time, even as stubs):
    SelfQueryResult        — dataclass with 4 fields
    extract_filter         — query -> SelfQueryResult
    search_with_self_query — query -> (list[Chunk], SelfQueryResult)

What you implement:
    1. A Groq LLM call (Llama 3.3 70B) that takes a free-text query and
       returns a JSON object: {where_filter, semantic_query, reasoning}.
    2. A pipeline wrapper that runs hybrid+rerank with the extracted filter,
       and ABSTAINS (returns []) when the filter matches zero docs — do NOT
       silently fall back to no-filter.

The corpus schema and the Chroma `where` operator surface are documented in
README.md. You should not have to look outside this folder.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from datetime import date

import requests

from retrieval import Chunk


GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.3-70b-versatile"

TODAY = date(2026, 4, 26)


@dataclass
class SelfQueryResult:
    where_filter: dict | None
    semantic_query: str
    reasoning: str
    elapsed_ms: float


SYSTEM_PROMPT = f"""You convert a free-text support-ticket query into a structured Chroma metadata filter PLUS a cleaned semantic query.

Today's date is {TODAY.isoformat()}.

CORPUS METADATA SCHEMA (use ONLY these fields and values):
- category: "billing" | "technical" | "feature_request" | "account" | "integration"
- tier: "enterprise" | "business" | "starter" | "free"
- status: "open" | "pending" | "resolved"
- date: integer YYYYMMDD (e.g. 20260325). NOT a string.
- error_code: string like "ERR_4021" (or "" if none)
- sku: "NIMBUS-4012" | "ATLAS-7700" | "PHOENIX-X1"

CHROMA `where` OPERATORS (use ONLY these):
- {{"field": {{"$eq": "value"}}}}
- {{"field": {{"$ne": "value"}}}}
- {{"field": {{"$gte": <int>}}}}    (date is int YYYYMMDD)
- {{"field": {{"$lte": <int>}}}}
- {{"field": {{"$in": ["v1", "v2"]}}}}
- For 2 OR MORE conditions, wrap in: {{"$and": [clause1, clause2, ...]}}

COMMON MISTAKE — DO NOT do this:
  {{"date": {{"$gte": 20260101, "$lte": 20260331}}}}     <- WRONG, two operators on one key
Always split into $and:
  {{"$and": [{{"date": {{"$gte": 20260101}}}}, {{"date": {{"$lte": 20260331}}}}]}}    <- CORRECT

DATE PHRASE RESOLUTION (today = {TODAY.isoformat()}, dates are int YYYYMMDD):
- "today"                -> $eq 20260426
- "yesterday"            -> $eq 20260425
- "this week"            -> $gte 20260420
- "last week"            -> $gte 20260413 AND $lte 20260419
- "this month" / "April 2026" -> $gte 20260401 AND $lte 20260430
- "last month" / "March 2026" -> $gte 20260301 AND $lte 20260331  (CALENDAR MONTH ONLY — March 1 through March 31, NOT a rolling 30-day window)
- "past month" / "last 30 days" -> $gte 20260326  (ROLLING 30-DAY WINDOW — different from "last month")
- "this quarter" / "Q2 2026" -> $gte 20260401 AND $lte 20260630
- "last quarter" / "first quarter" / "Q1 2026" -> $gte 20260101 AND $lte 20260331
- "January 2026" -> $gte 20260101 AND $lte 20260131
- "February 2026" -> $gte 20260201 AND $lte 20260228
- "March 2026" -> $gte 20260301 AND $lte 20260331
- "since April" / "since April 2026" -> $gte 20260401
- "this year" / "in 2026" -> $gte 20260101 AND $lte 20261231

CONTRAST EXAMPLE — "last month" vs "past month":
- "tickets from LAST MONTH"  -> {{"$and":[{{"date":{{"$gte":20260301}}}},{{"date":{{"$lte":20260331}}}}]}}   (calendar March)
- "tickets from THE PAST MONTH" -> {{"date":{{"$gte":20260326}}}}   (rolling 30 days)
These are DIFFERENT. Do not collapse them.

OUTPUT — JSON ONLY with these exact keys (no markdown, no commentary):
{{
  "where_filter": <object or null>,
  "semantic_query": <string with filter terms removed; can be empty if query is purely metadata>,
  "reasoning": <one short sentence>
}}

RULES:
1. If the query has NO metadata signal at all (pure semantic like "editor freezes on PDFs"), return where_filter=null and semantic_query=the original query unchanged.
2. Strip the words you used for the filter from semantic_query. Examples:
   - "billing issues from enterprise customers" -> semantic_query="issues"
   - "feature requests we have logged" -> semantic_query="we have logged"
   - "open technical issues" -> semantic_query="issues"
   - "PDF attachment causes editor to freeze" -> semantic_query="PDF attachment causes editor to freeze" (no filter terms to strip)
3. For 2+ conditions ALWAYS use $and. Never put two operators on the same key in one dict.
4. Do not invent fields outside the schema.
5. error_code values like ERR_2210, ERR_4099 are exact tokens — match them with $eq.
6. SKU values like ATLAS-7700, NIMBUS-4012, PHOENIX-X1 are exact tokens — match with $eq or $in.
7. "opened" is a VERB referring to ticket creation date, NOT status. "tickets opened in March" means "tickets filed/created in March", regardless of current status. Do NOT extract status="open" from the word "opened". Status filter only applies when the query explicitly says "open" / "pending" / "resolved" as adjectives describing the current state.
8. Mind the calendar-vs-rolling distinction for date phrases:
   - "last month" = previous calendar month (use full $gte AND $lte range)
   - "past month" / "last 30 days" = rolling 30-day window (use just $gte)
   These produce different results. Match the user's phrasing exactly.
"""


# === My Solution ===
# def _call_llm(prompt: str) -> str:
#     """One Groq call, returns raw JSON string content. Retries with backoff on 429."""
#     if not os.environ.get("GROQ_API_KEY"):
#         raise RuntimeError("GROQ_API_KEY not set")
#     backoffs = [2.0, 5.0, 12.0]
#     for attempt, wait in enumerate([0.0, *backoffs]):
#         if wait:
#             time.sleep(wait)
#         response = requests.post(...)
#         if response.status_code == 429 and attempt < len(backoffs):
#             continue
#         response.raise_for_status()
#         return response.json()["choices"][0]["message"]["content"]
#     raise RuntimeError("Groq 429 after retries")
#
# Verify-agent flagged: hard-coded backoff (~19s total) is shorter than Groq's
# per-minute reset window when 25 eval calls go out back-to-back. Two consecutive
# eval runs failed on 429.

# === Clean Version ===
# Improvements:
#   1. Respect Groq's Retry-After header when present (server tells us exactly when to retry)
#   2. Add jitter to backoff so concurrent clients don't synchronize
#   3. Retry on 5xx + connection errors too (not just 429)
#   4. Longer max-wait floor for sustained workloads (eval bursts)
def _call_llm(prompt: str) -> str:
    import random
    if not os.environ.get("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY not set")
    base_backoffs = [3.0, 8.0, 20.0, 45.0]
    last_err: Exception | None = None
    for attempt, base_wait in enumerate([0.0, *base_backoffs]):
        if base_wait:
            time.sleep(base_wait + random.uniform(0, base_wait * 0.25))
        try:
            response = requests.post(
                GROQ_URL,
                headers={"Authorization": f"Bearer {os.environ['GROQ_API_KEY']}"},
                json={
                    "model": GROQ_MODEL,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                },
                timeout=60,
            )
        except (requests.ConnectionError, requests.Timeout) as e:
            last_err = e
            if attempt >= len(base_backoffs):
                raise
            continue
        if response.status_code == 429 or 500 <= response.status_code < 600:
            if attempt < len(base_backoffs):
                retry_after = response.headers.get("Retry-After")
                if retry_after:
                    try:
                        time.sleep(float(retry_after) + random.uniform(0, 1.0))
                    except ValueError:
                        pass
                continue
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]
    raise RuntimeError(f"Groq retries exhausted (last error: {last_err})")


def _parse_or_none(raw: str) -> dict | None:
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    return data


# === My Solution ===
# def _normalize_filter(f: dict | None) -> dict | None:
#     """Repairs:
#       1. Multi-key flat dicts ({a:{...}, b:{...}}) -> wrapped in $and.
#       2. Single-clause $and / $or -> unwrapped (Chroma requires >=2 clauses).
#       3. Recursively walks nested $and / $or.
#     """
#     ... (handled the two failure modes that surfaced during dev)
#
# Verify-agent flagged: the COMMON MISTAKE the system prompt warns most loudly
# against ({"date": {"$gte": ..., "$lte": ...}} — two operators on the same key)
# was NOT repaired. Chroma raises on that shape. Defense-in-depth means
# repairing every prompt-rule violation, not just the ones that bit during dev.

# === Clean Version ===
# Improvements:
#   1. Repairs same-key multi-operator dicts (the COMMON MISTAKE) by splitting into $and clauses
#   2. Same wraps + unwraps as before (multi-key flat, single-clause $and/$or)
#   3. Recursive on $and/$or nesting
def _normalize_filter(f: dict | None) -> dict | None:
    if not f or not isinstance(f, dict):
        return f
    keys = list(f.keys())

    if len(keys) > 1 and not any(k.startswith("$") for k in keys):
        clauses = [{k: f[k]} for k in keys]
        return _normalize_filter({"$and": clauses})

    if len(keys) == 1 and not keys[0].startswith("$"):
        field = keys[0]
        op_dict = f[field]
        if isinstance(op_dict, dict) and len(op_dict) > 1 and all(o.startswith("$") for o in op_dict):
            clauses = [{field: {op: val}} for op, val in op_dict.items()]
            return _normalize_filter({"$and": clauses})

    if "$and" in f and isinstance(f["$and"], list):
        clauses = [_normalize_filter(c) for c in f["$and"]]
        clauses = [c for c in clauses if c]
        if len(clauses) == 1:
            return clauses[0]
        if len(clauses) == 0:
            return None
        return {"$and": clauses}

    if "$or" in f and isinstance(f["$or"], list):
        clauses = [_normalize_filter(c) for c in f["$or"]]
        clauses = [c for c in clauses if c]
        if len(clauses) == 1:
            return clauses[0]
        if len(clauses) == 0:
            return None
        return {"$or": clauses}

    return f


_CACHE: dict = {}


def _ensure_loaded() -> None:
    if "loaded" in _CACHE:
        return
    from retrieval import (
        BM25Index,
        build_id_index,
        get_or_create_collection,
        ingest_dense,
        load_tickets,
    )
    tickets = load_tickets()
    collection = get_or_create_collection()
    ingest_dense(collection, tickets)
    id_index = build_id_index(tickets)
    _CACHE.update(
        loaded=True,
        collection=collection,
        bm25=BM25Index(tickets),
        id_index=id_index,
        id2text={tid: t["text"] for tid, t in id_index.items()},
    )


def _run_filtered_pipeline(query: str, top_k: int, where: dict | None) -> list[Chunk]:
    """Run hybrid+rerank with optional `where` filter.

    Returns [] when the filter is non-None and matches zero docs (abstention).
    The cheap collection.get() pre-check skips the expensive hybrid+rerank
    when there's nothing to score.
    """
    from retrieval import hits_to_chunks, search_hybrid_rerank

    _ensure_loaded()
    collection = _CACHE["collection"]

    if where:
        got = collection.get(where=where, include=[])
        if not got["ids"]:
            return []

    hits = search_hybrid_rerank(
        collection=collection,
        bm25_index=_CACHE["bm25"],
        id2text=_CACHE["id2text"],
        query=query,
        k=top_k,
        where=where,
    )
    return hits_to_chunks(hits, _CACHE["id_index"])


def extract_filter(query: str) -> SelfQueryResult:
    """LLM extracts a Chroma `where` filter + the cleaned semantic query.

    Retries once on parse failure. If still malformed, falls back to a
    passthrough result (no filter, original query) so the caller never
    crashes on bad LLM output.
    """
    t0 = time.perf_counter()
    raw = _call_llm(query)
    parsed = _parse_or_none(raw)
    if parsed is None:
        raw = _call_llm(query)
        parsed = _parse_or_none(raw)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if parsed is None:
        return SelfQueryResult(
            where_filter=None,
            semantic_query=query,
            reasoning="LLM returned malformed output after retry; falling back to no filter",
            elapsed_ms=elapsed_ms,
        )

    semantic = parsed.get("semantic_query")
    if not semantic:
        semantic = query

    return SelfQueryResult(
        where_filter=_normalize_filter(parsed.get("where_filter")),
        semantic_query=semantic,
        reasoning=parsed.get("reasoning") or "",
        elapsed_ms=elapsed_ms,
    )


def search_with_self_query(query: str, top_k: int = 5) -> tuple[list[Chunk], SelfQueryResult]:
    """Self-query pipeline:
        extract_filter(query)
            -> _run_filtered_pipeline(semantic_query, top_k, where=where_filter)
            -> top_k Chunks

    Abstention: when the filter is non-None but matches zero docs in Chroma,
    returns ([], result). The result still carries the over-constrained
    filter so the caller can see what happened.
    """
    result = extract_filter(query)
    semantic = (result.semantic_query or "").strip() or query
    chunks = _run_filtered_pipeline(semantic, top_k, where=result.where_filter)
    return chunks, result
