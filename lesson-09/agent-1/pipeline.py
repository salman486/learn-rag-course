"""Three pipeline configs for lesson 9 — baseline, llm_rerank, contextual_llm_rerank.

All three end at top-5 chunks. Cross-encoder is part of every config; the LLM
listwise rerank stacks ON TOP of the cross-encoder, never replaces it. The
contextual config swaps the underlying index — same retrieve+rerank stack on
top of richer chunks.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from typing import Literal

import requests

from contextual_index import index_contextual, index_naive
from llm_rerank import listwise_rerank
from retrieval import (
    build_bm25_index,
    cross_encoder_rerank,
    load_corpus,
    reciprocal_rank_fusion,
    search_bm25,
    search_dense,
)


ConfigName = Literal["baseline", "llm_rerank", "contextual_llm_rerank"]
VALID_CONFIGS: tuple[ConfigName, ...] = ("baseline", "llm_rerank", "contextual_llm_rerank")


# --- Production policy knobs (eval-driven dev) -------------------------------
# Threshold targets: faithfulness >= 0.85 is the bar we won't ship below.
# A drop here is the eval-driven gate firing — block the deploy, fix the cause.
THRESHOLD_FAITHFULNESS = 0.85
THRESHOLD_CONTEXT_PRECISION = 0.70
# -----------------------------------------------------------------------------


GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
# 8B-instant: 30k TPM free tier (vs 70B's 6k). Answer generation needs grounding,
# not deep reasoning — 8B is sufficient and survives 30+ rapid calls without TPM hits.
ANSWER_LLM_MODEL = "llama-3.1-8b-instant"

ABSTAIN_PHRASE = "This question is outside of my learning scope."


ANSWER_PROMPT = """You are a careful cooking assistant. Answer the question using ONLY the recipe context below.
Rules:
- Be concise. 1-3 sentences.
- Quote facts directly from the context (quantities, times, temperatures).
- If the context does NOT contain the answer, reply EXACTLY: "{abstain_phrase}"
- Do not invent ingredients, steps, or numbers.

Context:
{context}

Question: {question}
Answer:"""


@dataclass
class PipelineResult:
    config: str
    query: str
    contexts: list[str]            # the retrieved chunk texts (top-k)
    chunk_ids: list[str]
    answer: str
    latency_s: float


def _setup_collection(config: ConfigName):
    """Returns (collection, bm25_index). Builds the right index for the config."""
    docs = load_corpus()
    if config == "contextual_llm_rerank":
        collection = index_contextual(docs)
    else:
        collection = index_naive(docs)
    bm25_index = build_bm25_index(collection)
    return collection, bm25_index


def _hybrid_search(collection, bm25_index, query: str, overfetch: int) -> list[tuple[str, float]]:
    dense_hits = search_dense(collection, query, top_k=overfetch)
    bm25_hits = search_bm25(bm25_index, query, top_k=overfetch)
    fused = reciprocal_rank_fusion(
        [[cid for cid, _ in dense_hits], [cid for cid, _ in bm25_hits]]
    )
    return fused


def _hydrate(collection, ids: list[str]) -> list[tuple[str, str]]:
    """For contextual chunks, return the ORIGINAL chunk text (no prepended blurb)
    so downstream stages see the human-readable text, not the LLM context blurb."""
    if not ids:
        return []
    data = collection.get(ids=ids)
    text_by_id = {}
    for cid, doc, meta in zip(data["ids"], data["documents"], data.get("metadatas") or [{}] * len(data["ids"])):
        original = (meta or {}).get("original_chunk")
        text_by_id[cid] = original if original else doc
    return [(cid, text_by_id[cid]) for cid in ids if cid in text_by_id]


def run_pipeline(query: str, config: ConfigName, top_k: int = 5) -> tuple[list[str], list[str], float]:
    """Returns (chunk_ids, chunk_texts, latency_seconds)."""
    if config not in VALID_CONFIGS:
        raise ValueError(f"unknown config: {config!r}")

    t0 = time.perf_counter()
    collection, bm25_index = _setup_collection(config)

    if config == "baseline":
        # lesson 6 shape: hybrid (overfetch 15) → cross-encoder rerank top-15 → top-5
        fused = _hybrid_search(collection, bm25_index, query, overfetch=15)[:15]
        candidates = _hydrate(collection, [cid for cid, _ in fused])
        ranked = cross_encoder_rerank(query, candidates, top_k=top_k)
    else:
        # llm_rerank + contextual_llm_rerank: hybrid (30) → cross-encoder top-20 → LLM listwise top-10 → 5
        fused = _hybrid_search(collection, bm25_index, query, overfetch=30)[:30]
        candidates = _hydrate(collection, [cid for cid, _ in fused])
        ce_ranked = cross_encoder_rerank(query, candidates, top_k=20)
        # rebuild (id, text) preserving cross-encoder order
        text_by_id = {cid: text for cid, text in candidates}
        ce_pairs = [(cid, text_by_id[cid]) for cid, _ in ce_ranked if cid in text_by_id]
        # listwise over the top-10 of the cross-encoder list
        listwise_input = ce_pairs[:10]
        permuted = listwise_rerank(query, listwise_input, window_size=10, stride=5, top_k=top_k)
        ranked = [(cid, 0.0) for cid, _ in permuted]

    chunk_ids = [cid for cid, _ in ranked]
    text_by_id_all = {cid: text for cid, text in candidates}
    chunk_texts = [text_by_id_all.get(cid, "") for cid in chunk_ids]
    elapsed = time.perf_counter() - t0
    return chunk_ids, chunk_texts, elapsed


def generate_answer(question: str, contexts: list[str]) -> str:
    """Generate a grounded answer from the retrieved chunks. Llama 3.3 70B."""
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set")
    context_block = "\n\n---\n\n".join(contexts)
    prompt = ANSWER_PROMPT.format(
        context=context_block, question=question, abstain_phrase=ABSTAIN_PHRASE,
    )

    last_err: str = "no attempts ran"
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


def run_full_pipeline(query: str, config: ConfigName, top_k: int = 5) -> PipelineResult:
    chunk_ids, chunk_texts, latency_s = run_pipeline(query, config, top_k=top_k)
    answer = generate_answer(query, chunk_texts)
    return PipelineResult(
        config=config,
        query=query,
        contexts=chunk_texts,
        chunk_ids=chunk_ids,
        answer=answer,
        latency_s=latency_s,
    )
