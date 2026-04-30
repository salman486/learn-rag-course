"""Lesson 8 user-1 — YOUR IMPLEMENTATION GOES HERE.

Goal: apply Anthropic's contextual retrieval to the support-ticket corpus.
Each ticket gets a one-sentence LLM-generated context blurb prepended to its
body before embedding AND BM25 indexing.

THE SPEC

  For each ticket, the blurb must encode three things, in one sentence:
    - product area (the SKU's product family, e.g. "Atlas analytics platform"
      for ATLAS-7700, or you can synthesize from the ticket text if SKU is empty)
    - customer tier (starter / business / enterprise)
    - resolution status (open / pending / resolved)

  The blurb is prepended to the ticket text before embedding (dense) and
  before BM25 indexing. You do this in the SAME doc — one Chroma collection,
  documents = "[BLURB]\\n\\n[TICKET]", metadata carries the original blurb
  separately so eval can inspect it.

  Idempotent ingestion: if the contextual collection has count() > 0, return it.
  Disk cache: contexts go to .context_cache.json so re-runs are free.

WHAT IS PROVIDED FOR YOU

  - retrieval.py — dense / BM25 / RRF / hybrid / rerank primitives
  - _groq_chat() below — Groq client with rate-limit retry/backoff
  - _load_cache(), _save_cache() below — disk cache helpers
  - CONTEXTUAL_PROMPT below — left for you to design (see TODO)

WHAT YOU IMPLEMENT (4 functions)

  1. CONTEXTUAL_PROMPT — the prompt template (string with {ticket} placeholder)
  2. generate_context(ticket) -> str — one LLM call, returns the blurb
  3. build_contextual_documents(tickets) -> (ids, documents, metadatas)
       — for every ticket, generate_context() with caching, prepend, build the
         three parallel lists ready to hand to retrieval.ingest()
  4. index_contextual(tickets) -> Chroma collection
       — wires it all together; idempotent via the count() > 0 guard

YOUR TARGETS

  - 4 functions, ~50-80 lines of code total.
  - Tests in tests/test_contextual.py must pass.
  - eval.py must show ≥20% reduction in retrieval failure rate vs the baseline
    on the 30-query eval set (eval_contextual.json).
  - Bonus: report indexing cost in tokens (count from API usage field) and
    estimate $/M-tokens.

COST NOTE

  Free-tier Groq has a tokens-per-minute window (~12k for the 8B model). At
  ~600 tokens per call, sequential pacing keeps you under the limit. Use the
  disk cache so you never re-spend on already-generated contexts.

  In production with Anthropic + prompt caching: cache-write doc once at 1.25x
  input price, cache-read on subsequent chunks at 0.10x input price. On a
  35-ticket corpus the savings are negligible; the technique scales the same
  way at production volumes.

DEFAULT PROVIDER

  Groq Llama-3.1-8B-instant (same as lesson 8 agent-1). The 70B model has a
  daily token cap that's easy to blow through.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
    load_dotenv(Path(__file__).parent.parent.parent / "lesson-04" / "agent-1" / ".env")
except ImportError:
    pass

from retrieval import (
    CONTEXTUAL_PATH,
    CONTEXTUAL_COLLECTION,
    get_or_create_collection,
    ingest,
    ticket_metadata,
)


HERE = Path(__file__).parent
CONTEXT_CACHE_PATH = HERE / ".context_cache.json"

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.1-8b-instant"


# =============================================================================
# Helpers — already implemented for you
# =============================================================================


def _groq_chat(prompt: str, temperature: float = 0.0, retries: int = 8) -> tuple[str, dict]:
    """Send one chat request to Groq. Returns (content, usage) where usage is
    the response.usage dict so you can total token costs.

    Retries on 429 with retry-after; exponential backoff on transient errors.
    Use the returned usage dict to estimate indexing cost.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set")
    last_err = "no attempts ran"
    for attempt in range(retries + 1):
        try:
            response = requests.post(
                GROQ_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": GROQ_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                },
                timeout=60,
            )
            if response.status_code == 429:
                retry_after = response.headers.get("retry-after")
                wait = float(retry_after) if retry_after else (8.0 * (attempt + 1))
                last_err = f"429 (retry-after={retry_after})"
                time.sleep(min(wait + 1.5, 65.0))
                continue
            response.raise_for_status()
            payload = response.json()
            content = payload["choices"][0]["message"]["content"].strip()
            usage = payload.get("usage", {})
            return content, usage
        except Exception as exc:
            last_err = repr(exc)
            if attempt < retries:
                time.sleep(2.0 + 2.0 * attempt)
    raise RuntimeError(f"Groq call failed after retries: {last_err}")


def _load_cache() -> dict:
    if CONTEXT_CACHE_PATH.exists():
        return json.loads(CONTEXT_CACHE_PATH.read_text())
    return {}


def _save_cache(cache: dict) -> None:
    CONTEXT_CACHE_PATH.write_text(json.dumps(cache, indent=2))


# =============================================================================
# YOUR IMPLEMENTATION STARTS HERE
# =============================================================================


# Plain-instructions + one-shot prompt. The example uses a synthetic ticket
# (NOT in the eval set) so the few-shot doesn't bias retrieval scoring.
# Format slots: {title}, {body}, {sku}, {tier}, {status} — filled per ticket.
CONTEXTUAL_PROMPT = """You are summarizing a support ticket in one sentence for search retrieval.

Output ONLY one sentence in this form:
[product area] issue; [tier]-tier customer; [status].

Where "product area" means the product or area the ticket is about, inferred from the SKU and ticket content. Tier and status come from the fields below.

Example
-------
Title: Profile picture upload fails on Safari
Body: Customer on Business plan reports their avatar upload returns a generic error message even though the file is well under the documented 5 MB limit. Reproduces in fresh Safari profiles.
SKU: NIMBUS-4012
Tier: business
Status: pending

Output: Nimbus profile-upload issue; business-tier customer; pending.

Your turn
---------
Title: {title}
Body: {body}
SKU: {sku}
Tier: {tier}
Status: {status}

Output:"""


def generate_context(ticket: dict) -> tuple[str, dict]:
    """One LLM call. Returns (blurb_string, usage_dict).

    Empty SKU (billing / feature-request tickets) is passed as "" — the LLM
    infers product area from body content in those cases.
    """
    prompt = CONTEXTUAL_PROMPT.format(
        title=ticket["title"],
        body=ticket["body"],
        sku=ticket.get("sku") or "",
        tier=ticket["tier"],
        status=ticket["status"],
    )
    blurb, usage = _groq_chat(prompt, temperature=0.0)
    return blurb.strip(), usage


def build_contextual_documents(
    tickets: list[dict],
) -> tuple[list[str], list[str], list[dict], dict]:
    """For every ticket, get-or-generate its context, prepend to ticket text,
    return (ids, documents, metadatas, total_usage) in input order.

    Cache by ticket id. Save cache every 5 NEW generations so a 429 storm
    doesn't lose work. Cache hits cost zero — total_usage tracks only this
    run's actual API consumption.
    """
    cache = _load_cache()
    ids: list[str] = []
    documents: list[str] = []
    metadatas: list[dict] = []
    total_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    new_generations = 0
    for t in tickets:
        tid = t["id"]
        if tid in cache:
            blurb = cache[tid]
        else:
            blurb, usage = generate_context(t)
            cache[tid] = blurb
            new_generations += 1
            for k in total_usage:
                total_usage[k] += int(usage.get(k, 0) or 0)
            if new_generations % 5 == 0:
                _save_cache(cache)
                print(f"  [contextual] generated {new_generations} new contexts (cached so far: {len(cache)})")

        ids.append(tid)
        documents.append(f"{blurb}\n\n{t['text']}")
        metadatas.append(ticket_metadata(t, extra={
            "prepended_context": blurb,
            "original_text": t["text"],
        }))

    _save_cache(cache)
    return ids, documents, metadatas, total_usage


def index_contextual(tickets: list[dict]):
    """Idempotent contextual indexing — build documents once, reuse forever."""
    collection = get_or_create_collection(CONTEXTUAL_PATH, CONTEXTUAL_COLLECTION)

    # === My Solution ===
    # if collection.count() > 0:
    #     return collection

    # === Clean Version ===
    # Two changes:
    #   1. count() > 0 only proves "some" docs exist — a crash mid-ingest leaves
    #      a half-populated collection that this guard would happily reuse forever.
    #      count() == len(tickets) is the real "fully populated" check.
    #   2. If counts mismatch but >0, we're in a half-built state. Failing closed
    #      (here: rebuild from scratch by deleting & re-creating) is safer than
    #      querying a poisoned index. In production you'd probably just raise
    #      and require manual intervention.
    n = collection.count()
    if n == len(tickets):
        return collection
    if n > 0:
        # half-built — wipe and rebuild rather than serve stale half-data
        collection.delete(ids=collection.get()["ids"])

    ids, documents, metadatas, total_usage = build_contextual_documents(tickets)

    # Surface indexing cost so the eval/CLI can report $/M-tokens.
    # Groq Llama-3.1-8B-instant pricing (April 2026): ~$0.05/M input + $0.08/M output
    in_cost_per_m = 0.05
    out_cost_per_m = 0.08
    pt = total_usage["prompt_tokens"]
    ct = total_usage["completion_tokens"]
    est_cost = (pt / 1_000_000.0) * in_cost_per_m + (ct / 1_000_000.0) * out_cost_per_m
    print(
        f"  [contextual] indexing cost — prompt={pt} completion={ct} "
        f"total={total_usage['total_tokens']} tokens; "
        f"≈ ${est_cost:.6f} ({est_cost * 1_000_000 / max(total_usage['total_tokens'], 1):.4f} $/M-tokens effective)"
    )

    ingest(collection, ids, documents, metadatas)
    return collection
