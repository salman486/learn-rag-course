"""Contextual chunking — Anthropic-style LLM blurb prepended to each chunk.

Sequential generation with on-disk JSON cache so re-runs are free. Same
pattern as lesson 8.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

import requests

from retrieval import (
    Chunk,
    Document,
    chunk_recursive,
    embed_passages,
    get_or_create_collection,
    ingest_chunks,
)


HERE = Path(__file__).parent
CONTEXT_CACHE_PATH = HERE / "data" / ".context_cache.json"

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
CONTEXT_LLM_MODEL = "llama-3.1-8b-instant"

NAIVE_PATH = str(HERE / "chroma_data_naive")
NAIVE_NAME = "naive_chunks"
CONTEXTUAL_PATH = str(HERE / "chroma_data_contextual")
CONTEXTUAL_NAME = "contextual_chunks"


# Anthropic's published prompt — https://www.anthropic.com/news/contextual-retrieval
CONTEXTUAL_PROMPT = """<document>
{whole_doc}
</document>

Here is the chunk we want to situate within the whole document:
<chunk>
{chunk}
</chunk>

Please give a short succinct context to situate this chunk within the overall document for the purposes of improving search retrieval of the chunk. Answer ONLY with the succinct context and nothing else."""


def _groq_chat(prompt: str, temperature: float = 0.0, retries: int = 8) -> str:
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set")
    last_err: str = "no attempts ran"
    for attempt in range(retries + 1):
        try:
            response = requests.post(
                GROQ_URL,
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": CONTEXT_LLM_MODEL,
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
            return response.json()["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            last_err = repr(exc)
            if attempt < retries:
                time.sleep(2.0 + 2.0 * attempt)
    raise RuntimeError(f"Groq call failed after retries: {last_err}")


def _load_context_cache() -> dict[str, str]:
    if CONTEXT_CACHE_PATH.exists():
        return json.loads(CONTEXT_CACHE_PATH.read_text())
    return {}


def _save_context_cache(cache: dict[str, str]) -> None:
    CONTEXT_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CONTEXT_CACHE_PATH.write_text(json.dumps(cache, indent=2))


def _build_naive_chunks(docs: list[Document]) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        for idx, text in enumerate(chunk_recursive(d.text)):
            out.append(Chunk(
                chunk_id=f"{d.doc_id}::{idx:03d}",
                text=text,
                source=d.source,
                doc_id=d.doc_id,
                chunk_index=idx,
            ))
    return out


def _build_contextual_chunks(docs: list[Document]) -> list[Chunk]:
    naive = _build_naive_chunks(docs)
    doc_text_by_id = {d.doc_id: d.text for d in docs}
    cache = _load_context_cache()

    contexts: dict[str, str] = dict(cache)
    todo = [c for c in naive if c.chunk_id not in contexts]
    print(f"  [contextual] {len(naive)} chunks total, {len(todo)} to generate "
          f"({len(contexts)} cached)")

    for i, c in enumerate(todo, start=1):
        whole_doc = doc_text_by_id[c.doc_id]
        ctx = _groq_chat(CONTEXTUAL_PROMPT.format(whole_doc=whole_doc, chunk=c.text))
        contexts[c.chunk_id] = ctx
        if i % 5 == 0 or i == len(todo):
            _save_context_cache(contexts)
            print(f"  [contextual] generated {i}/{len(todo)}")
        time.sleep(0.4)

    _save_context_cache(contexts)

    contextual: list[Chunk] = []
    for c in naive:
        ctx = contexts[c.chunk_id]
        contextual.append(Chunk(
            chunk_id=c.chunk_id,
            text=f"{ctx}\n\n{c.text}",  # prepend before BOTH embedding and BM25
            source=c.source,
            doc_id=c.doc_id,
            chunk_index=c.chunk_index,
            metadata={"prepended_context": ctx, "original_chunk": c.text},
        ))
    return contextual


def index_naive(docs: list[Document]):
    collection = get_or_create_collection(NAIVE_PATH, NAIVE_NAME)
    if collection.count() > 0:
        return collection
    chunks = _build_naive_chunks(docs)
    embeddings = embed_passages([c.text for c in chunks])
    ingest_chunks(collection, chunks, embeddings)
    return collection


def index_contextual(docs: list[Document]):
    collection = get_or_create_collection(CONTEXTUAL_PATH, CONTEXTUAL_NAME)
    if collection.count() > 0:
        return collection
    chunks = _build_contextual_chunks(docs)
    embeddings = embed_passages([c.text for c in chunks])
    ingest_chunks(collection, chunks, embeddings)
    return collection
