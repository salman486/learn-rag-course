"""Lesson 7 — query understanding.

Four rewrite strategies + an LLM router. The teaching arc:
the lesson 6 reranker failed because the QUERY was wrong. Reranking can
only reorder what retrieval returned; if retrieval missed the right doc,
no reranker can save you. Fixing the query fixes that.
"""

import os
import time
from dataclasses import dataclass, field
from typing import Optional

import requests

from retrieval import (
    HYBRID_OVERFETCH,
    embed_passages,
    reciprocal_rank_fusion,
    search_bm25,
    search_dense,
    search_dense_with_embedding,
    search_hybrid,
)


GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.3-70b-versatile"

VALID_STRATEGIES = ("passthrough", "hyde", "multi_query", "decomposition")


@dataclass
class RewriteResult:
    strategy: str
    sub_queries: list[str]
    use_embedding: Optional[list[float]] = None
    reasoning: str = ""
    elapsed_ms: float = 0.0
    extra: dict = field(default_factory=dict)  # e.g. hypothetical_doc text for HyDE


def _groq_chat(prompt: str, temperature: float = 0.0, model: str = GROQ_MODEL) -> str:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY is not set. Put it in this folder's .env "
            "(or fall back to lesson-04/agent-1/.env)."
        )
    response = requests.post(
        GROQ_URL,
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
        },
        timeout=30,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


# ------------------------------------------------------------------
# Strategy 1 — passthrough
# ------------------------------------------------------------------

def rewrite_passthrough(query: str) -> RewriteResult:
    """The baseline. No LLM, no rewrite. Sometimes the query is already perfect."""
    return RewriteResult(
        strategy="passthrough",
        sub_queries=[query],
        use_embedding=None,
        reasoning="passthrough — query used verbatim",
        elapsed_ms=0.0,
    )


# ------------------------------------------------------------------
# Strategy 2 — HyDE (Hypothetical Document Embeddings)
# ------------------------------------------------------------------

HYDE_PROMPT = """You are a cookbook writer. Write a single short paragraph (2-3 sentences) that DIRECTLY answers this question as if you were quoting from a real recipe in this cookbook. Don't hedge, don't explain — just write what the recipe would say. Use vocabulary a real recipe step would use (ingredients, times, temperatures, techniques).

The cookbook contains exactly these five recipes — name the right one explicitly and do NOT invent any other dish:
- lasagna (baked Italian pasta with meat sauce, bechamel, mozzarella)
- chocolate-chip-cookies (baked sweet, butter + sugar + flour + chocolate chips, no garlic, no savory ingredients)
- chicken-tikka-masala (Indian curry with marinated chicken, tomato cream sauce, garam masala)
- caesar-salad (cold salad, romaine, garlic-anchovy dressing, parmesan, croutons)
- miso-ramen (Japanese noodle soup, kombu/dashi broth, miso tare, tonkotsu-style toppings)

If the question asks which recipe does NOT contain or does NOT do something, name the recipe that fits and explicitly state what it does NOT contain. If it asks for a comparison across recipes, give the answer for the specific recipe that wins.

Question: {query}

Recipe excerpt:"""


def rewrite_hyde(query: str) -> RewriteResult:
    t0 = time.perf_counter()
    prompt = HYDE_PROMPT.format(query=query)
    hypothetical = _groq_chat(prompt, temperature=0.0)
    # Embed the hypothetical doc as a passage — it lives in passage-space.
    embedding = embed_passages([hypothetical])[0]
    elapsed = (time.perf_counter() - t0) * 1000
    return RewriteResult(
        strategy="hyde",
        sub_queries=[query],  # keep original for BM25 fallback
        use_embedding=embedding,
        reasoning=f"HyDE — embedded hypothetical answer ({len(hypothetical)} chars)",
        elapsed_ms=elapsed,
        extra={"hypothetical_doc": hypothetical},
    )


# ------------------------------------------------------------------
# Strategy 3 — multi-query expansion
# ------------------------------------------------------------------

MULTI_QUERY_PROMPT = """Generate {n} different ways to ask the same question. Vary the vocabulary and angle. Return one rewrite per line, no numbering, no commentary.

Question: {query}"""


def rewrite_multi_query(query: str, n: int = 3) -> RewriteResult:
    t0 = time.perf_counter()
    prompt = MULTI_QUERY_PROMPT.format(n=n, query=query)
    raw = _groq_chat(prompt, temperature=0.3)
    rewrites = [line.strip() for line in raw.splitlines() if line.strip()]
    rewrites = [r for r in rewrites if r.lower() != query.lower()]
    elapsed = (time.perf_counter() - t0) * 1000
    sub_queries = [query, *rewrites]
    return RewriteResult(
        strategy="multi_query",
        sub_queries=sub_queries,
        use_embedding=None,
        reasoning=f"multi_query — original + {len(rewrites)} paraphrases",
        elapsed_ms=elapsed,
    )


# ------------------------------------------------------------------
# Strategy 4 — decomposition
# ------------------------------------------------------------------

DECOMPOSITION_PROMPT = """Break this question into simpler sub-questions that, when answered together, would answer the original. If the question compares across multiple specific items (recipes, dishes), generate EXACTLY ONE concrete sub-question per item that names that item explicitly AND the specific attribute being compared. Use vocabulary from the recipe domain (simmer, bake, rest, marinate, chill) instead of generic words like "step" or "cooking" — the goal is to retrieve the specific instruction, not generic recipe content. Return one sub-question per line, no numbering, no commentary. If the question is already simple enough, return it unchanged on a single line.

The available recipes are: lasagna, chocolate-chip-cookies, chicken-tikka-masala, caesar-salad, miso-ramen. Generate one sub-question per recipe, never two for the same recipe.

Examples:
Question: which recipe has the longest single hands-off cooking step?
->
how long does the miso-ramen broth simmer on the stove?
how long does the chicken-tikka-masala simmer in tomato sauce?
how long does the lasagna bake in the oven?
how long do the chocolate-chip-cookies bake on the sheet?
how long does the caesar-salad dressing chill before serving?

Question: {query}"""


def rewrite_decomposition(query: str) -> RewriteResult:
    t0 = time.perf_counter()
    prompt = DECOMPOSITION_PROMPT.format(query=query)
    raw = _groq_chat(prompt, temperature=0.0)
    sub_qs = [line.strip() for line in raw.splitlines() if line.strip()]
    if not sub_qs:
        sub_qs = [query]
    elapsed = (time.perf_counter() - t0) * 1000
    return RewriteResult(
        strategy="decomposition",
        sub_queries=sub_qs,  # do NOT prepend original — decomposition replaces
        use_embedding=None,
        reasoning=f"decomposition — {len(sub_qs)} sub-questions",
        elapsed_ms=elapsed,
    )


# ------------------------------------------------------------------
# Strategy 5 — adaptive router
# ------------------------------------------------------------------

ROUTER_PROMPT = """Classify this question into ONE of: passthrough, hyde, multi_query, decomposition.

Rules:
- 'passthrough' if the question contains specific keywords likely to appear verbatim in a document (proper nouns, exact technical terms, numeric IDs, distinctive nouns from the domain).
- 'hyde' if the question is short, vague, or paraphrases what's in the doc with different vocabulary, OR if the question contains negation ("NOT", "without", "doesn't", "no X") — bi-encoders fail on negation and HyDE's generated answer makes the polarity explicit.
- 'multi_query' if the question could be phrased multiple plausible ways and ambiguity is the main risk (e.g. 'best dish for date night').
- 'decomposition' if the question requires comparing or aggregating across MULTIPLE documents — keywords like "which recipe has the longest", "compare X and Y", "out of all", "across all".

Return the single word and nothing else.

Question: {query}"""


def route(query: str) -> str:
    raw = _groq_chat(ROUTER_PROMPT.format(query=query), temperature=0.0).strip().lower()
    # Sometimes the LLM returns punctuation or wraps in quotes; normalize.
    raw = raw.strip(".,'\"`* \n\t")
    for s in VALID_STRATEGIES:
        if raw == s or raw.startswith(s):
            return s
    return "passthrough"


# ------------------------------------------------------------------
# Orchestrator — strategy meets retriever
# ------------------------------------------------------------------

def _hybrid_for_subquery(query: str, fetch_k: int) -> list[str]:
    """Hybrid search returning just the ranked id list (no scores)."""
    dense_ids = [cid for cid, _ in search_dense(query, top_k=fetch_k)]
    bm25_ids = [cid for cid, _ in search_bm25(query, top_k=fetch_k)]
    fused = reciprocal_rank_fusion([dense_ids, bm25_ids])
    return [cid for cid, _ in fused]


def run_with_strategy(
    query: str,
    strategy: str,
    top_k: int = 5,
) -> tuple[list[tuple[str, float]], RewriteResult]:
    """Pick a rewriter, fan out to retrieval the way the strategy needs."""
    if strategy == "passthrough":
        rewrite = rewrite_passthrough(query)
        hits = search_hybrid(query, top_k=top_k)
        return hits, rewrite

    if strategy == "hyde":
        rewrite = rewrite_hyde(query)
        fetch_k = top_k * HYBRID_OVERFETCH
        dense_ids = [
            cid for cid, _ in search_dense_with_embedding(rewrite.use_embedding, top_k=fetch_k)
        ]
        bm25_ids = [cid for cid, _ in search_bm25(query, top_k=fetch_k)]
        fused = reciprocal_rank_fusion([dense_ids, bm25_ids])
        return fused[:top_k], rewrite

    if strategy in ("multi_query", "decomposition"):
        if strategy == "multi_query":
            rewrite = rewrite_multi_query(query)
        else:
            rewrite = rewrite_decomposition(query)
        fetch_k = top_k * HYBRID_OVERFETCH
        ranked_lists = [
            _hybrid_for_subquery(sq, fetch_k=fetch_k) for sq in rewrite.sub_queries
        ]
        fused = reciprocal_rank_fusion(ranked_lists)
        return fused[:top_k], rewrite

    raise ValueError(f"unknown strategy: {strategy!r}")


def run_auto(query: str, top_k: int = 5) -> tuple[list[tuple[str, float]], RewriteResult, str]:
    """Route + execute. Returns (hits, rewrite, chosen_strategy)."""
    chosen = route(query)
    hits, rewrite = run_with_strategy(query, chosen, top_k=top_k)
    return hits, rewrite, chosen
