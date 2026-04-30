"""Two pipeline modes for the support-ticket eval — baseline vs. LLM-rerank.

Both modes share the same hybrid retrieval + cross-encoder rerank backbone.
The `rerank` mode stacks an LLM listwise rerank ON TOP of the cross-encoder
on the top-10 candidates. End state for both: top-5 chunks + grounded answer.

Constants live here so `ragas_eval.py` can import the gating thresholds and
the mode list directly.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Literal

import requests

from retrieval import (
    build_bm25_from_collection,
    cross_encoder_rerank,
    hydrate_texts,
    index_tickets,
    listwise_rerank,
    load_tickets,
    search_hybrid,
)


Mode = Literal["baseline", "rerank"]
MODES: tuple[Mode, ...] = ("baseline", "rerank")


# --- Production policy knobs (eval-driven dev gate) -------------------------
THRESHOLD_FAITHFULNESS = 0.85
THRESHOLD_CONTEXT_PRECISION = 0.70
REGRESSION_TOLERANCE = 0.02
# ----------------------------------------------------------------------------


GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
ANSWER_LLM_MODEL = "llama-3.1-8b-instant"

ABSTAIN_PHRASE = "This question is outside of my learning scope."


ANSWER_PROMPT = """You are a careful support assistant. Answer the question using ONLY the support-ticket context below.
Rules:
- Be concise. 1-3 sentences.
- Quote facts directly from the context (error codes, SKUs, tiers, dates, symptoms).
- If the context does NOT contain the answer, reply EXACTLY: "{abstain_phrase}"
- Do not invent ticket ids, error codes, or symptoms.

Context:
{context}

Question: {question}
Answer:"""


@dataclass
class PipelineResult:
    chunk_ids: list[str]
    contexts: list[str]
    answer: str
    latency_s: float


# Module-level cache so the eval loop doesn't rebuild Chroma + BM25 per query.
_COLLECTION = None
_BM25 = None


def _ensure_index():
    global _COLLECTION, _BM25
    if _COLLECTION is None:
        tickets = load_tickets()
        _COLLECTION = index_tickets(tickets)
        _BM25 = build_bm25_from_collection(_COLLECTION)
    return _COLLECTION, _BM25


def _retrieve(query: str, mode: Mode, top_k: int) -> tuple[list[str], list[str]]:
    collection, bm25_index = _ensure_index()

    if mode == "baseline":
        # hybrid (overfetch 15) → cross-encoder rerank → top_k
        fused = search_hybrid(collection, bm25_index, query, k=15)
        candidates = hydrate_texts(collection, [cid for cid, _ in fused])
        ranked = cross_encoder_rerank(query, candidates, top_k=top_k)
        text_by_id = {cid: text for cid, text in candidates}
        chunk_ids = [cid for cid, _ in ranked]
        contexts = [text_by_id.get(cid, "") for cid in chunk_ids]
        return chunk_ids, contexts

    if mode == "rerank":
        # hybrid (overfetch 30) → cross-encoder top-10 → LLM listwise → top_k
        fused = search_hybrid(collection, bm25_index, query, k=30)
        candidates = hydrate_texts(collection, [cid for cid, _ in fused])
        ce_ranked = cross_encoder_rerank(query, candidates, top_k=10)
        text_by_id = {cid: text for cid, text in candidates}
        ce_pairs = [(cid, text_by_id[cid]) for cid, _ in ce_ranked if cid in text_by_id]
        permuted = listwise_rerank(query, ce_pairs, window_size=10, stride=5, top_k=top_k)
        chunk_ids = [cid for cid, _ in permuted]
        contexts = [text for _, text in permuted]
        return chunk_ids, contexts

    raise ValueError(f"unknown mode: {mode!r}")


def generate_answer(question: str, contexts: list[str]) -> str:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set")
    context_block = "\n\n---\n\n".join(contexts)
    prompt = ANSWER_PROMPT.format(
        context=context_block, question=question, abstain_phrase=ABSTAIN_PHRASE,
    )

    last_err = "no attempts ran"
    for attempt in range(8):
        try:
            response = requests.post(
                GROQ_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": ANSWER_LLM_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0,
                },
                timeout=60,
            )
            if response.status_code == 429:
                retry_after = response.headers.get("retry-after")
                wait = float(retry_after) if retry_after else (8.0 * (attempt + 1))
                last_err = f"429 (retry-after={retry_after}, attempt {attempt + 1}/8)"
                time.sleep(min(wait + 1.5, 65.0))
                continue
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            last_err = repr(exc)
            time.sleep(2.0 + 2.0 * attempt)
    raise RuntimeError(f"answer generation failed after 8 attempts: {last_err}")


def run_pipeline(query: str, mode: Mode, top_k: int = 5) -> PipelineResult:
    """End-to-end retrieval + answer generation for one query.

    Returns chunk_ids, contexts, answer, and total latency (retrieval + answer).
    """
    if mode not in MODES:
        raise ValueError(f"unknown mode: {mode!r} — expected one of {MODES}")

    t0 = time.perf_counter()
    chunk_ids, contexts = _retrieve(query, mode, top_k=top_k)
    answer = generate_answer(query, contexts)
    elapsed = time.perf_counter() - t0
    return PipelineResult(
        chunk_ids=chunk_ids, contexts=contexts, answer=answer, latency_s=elapsed,
    )
