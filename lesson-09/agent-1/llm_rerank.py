"""Listwise LLM rerank with sliding window — RankGPT-style.

Cross-encoder is pointwise: it scores each (query, doc) pair alone and cannot
compare across docs. This module hands ALL candidates to an LLM in one prompt
and asks it to permute them. Permutation only — we never let the model
regenerate document text.

Sliding window: the LLM has a context limit, so for N candidates we process a
window of size `w` from end-to-front, sliding back by stride `s`. Winners
bubble forward. For our scale (top-20 → top-10) we use w=10, s=5 — only 2-3
LLM calls.
"""

from __future__ import annotations

import os
import re
import time

import requests


GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
# 8B handles 30 sequential queries × 2-3 listwise calls each within free-tier TPM.
# 70B sounds nicer but rate-limits the eval into 30+ minutes of 429-retry waltz.
RERANK_LLM_PRIMARY = "llama-3.1-8b-instant"
RERANK_LLM_FALLBACK = "llama-3.1-8b-instant"

DOC_TRUNCATE_CHARS = 300  # 20 × 300 ≈ 6k chars in prompt; safe for 70B context


# Canonical RankGPT prompt structure.
LISTWISE_PROMPT = """You are a helpful assistant that ranks documents based on their relevance to a query.

Query: {query}

I will provide you with {n} documents, each indicated by a numerical identifier [].
Rank the documents based on their relevance to the query.

{docs_block}

Output the ranking from MOST relevant to LEAST relevant. The output format should be a comma-separated list of identifiers, like: [3] > [1] > [2] > [4]
Only output the ranking. Do not include explanations, scores, or any other text."""


_SWAP_LOGGED = False


def _groq_chat(prompt: str, temperature: float = 0.0) -> str:
    """Try primary 70B; on TPD/quota error, swap to 8B and log once."""
    global _SWAP_LOGGED
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set")

    models = [RERANK_LLM_PRIMARY] if not _SWAP_LOGGED else [RERANK_LLM_FALLBACK]
    if not _SWAP_LOGGED:
        models.append(RERANK_LLM_FALLBACK)

    last_err: Exception | None = None
    for model in models:
        for attempt in range(5):
            try:
                response = requests.post(
                    GROQ_URL,
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": model,
                        "messages": [{"role": "user", "content": prompt}],
                        "temperature": temperature,
                    },
                    timeout=60,
                )
                if response.status_code == 429:
                    body = response.text[:300]
                    if "tokens per day" in body.lower() or "tpd" in body.lower():
                        if model == RERANK_LLM_PRIMARY and not _SWAP_LOGGED:
                            print(f"[llm_rerank] {model} hit TPD limit — swapping to {RERANK_LLM_FALLBACK}")
                            _SWAP_LOGGED = True
                            break
                    retry_after = response.headers.get("retry-after")
                    wait = float(retry_after) if retry_after else (5.0 * (attempt + 1))
                    time.sleep(min(wait + 1.0, 30.0))
                    continue
                response.raise_for_status()
                return response.json()["choices"][0]["message"]["content"].strip()
            except Exception as exc:
                last_err = exc
                time.sleep(2.0 + attempt)
        if _SWAP_LOGGED and model == RERANK_LLM_PRIMARY:
            continue  # try the fallback model
    raise RuntimeError(f"Groq listwise rerank failed: {last_err}")


def _build_prompt(query: str, window: list[tuple[str, str]]) -> str:
    """`window` is [(doc_id, doc_text), ...]; identifiers are 1..N for the LLM."""
    lines = []
    for i, (_id, text) in enumerate(window, start=1):
        truncated = text[:DOC_TRUNCATE_CHARS].replace("\n", " ").strip()
        lines.append(f"[{i}] {truncated}")
    return LISTWISE_PROMPT.format(query=query, n=len(window), docs_block="\n".join(lines))


_RANK_TOKEN = re.compile(r"\[(\d+)\]")


def _parse_permutation(response: str, n: int) -> list[int]:
    """Extract [N] tokens, dedup preserving order, append missing IDs at the end."""
    raw = [int(m.group(1)) for m in _RANK_TOKEN.finditer(response)]
    seen: set[int] = set()
    order: list[int] = []
    for r in raw:
        if 1 <= r <= n and r not in seen:
            seen.add(r)
            order.append(r)
    missing = [i for i in range(1, n + 1) if i not in seen]
    if missing:
        print(f"[llm_rerank] LLM dropped {len(missing)} ids; appending {missing} in original order")
    order.extend(missing)
    return order


def _rerank_window(
    query: str,
    candidates: list[tuple[str, str]],
) -> list[tuple[str, str]]:
    """One LLM call — permute the given window. Reorders by IDs only, never rewrites text."""
    if len(candidates) <= 1:
        return candidates
    prompt = _build_prompt(query, candidates)
    response = _groq_chat(prompt, temperature=0.0)
    perm = _parse_permutation(response, n=len(candidates))
    return [candidates[i - 1] for i in perm]


def listwise_rerank(
    query: str,
    candidates: list[tuple[str, str]],
    window_size: int = 10,
    stride: int = 5,
    top_k: int = 5,
) -> list[tuple[str, str]]:
    """Sliding-window listwise rerank, end-to-front.

    Start at the END (lowest-ranked candidates), reorder that window via the
    LLM, then slide back by `stride`. Winners from each step are still in the
    list and get re-evaluated against the next batch — so good docs bubble
    toward the front. After all slides, take the top_k.
    """
    if not candidates:
        return []
    n = len(candidates)
    if n <= window_size:
        return _rerank_window(query, candidates)[:top_k]

    ranked = list(candidates)
    end = n
    while end > 0:
        start = max(0, end - window_size)
        window = ranked[start:end]
        reordered = _rerank_window(query, window)
        ranked[start:end] = reordered
        if start == 0:
            break
        end = max(window_size, end - stride)  # ensure we eventually hit start=0
        if end <= window_size:
            end = window_size
            window = ranked[0:end]
            reordered = _rerank_window(query, window)
            ranked[0:end] = reordered
            break
    return ranked[:top_k]
