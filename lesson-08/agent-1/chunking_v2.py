"""Lesson 8 — four chunking + indexing strategies, side by side.

Each strategy ingests the SAME corpus into its OWN Chroma collection at its
OWN on-disk path so all four coexist and the eval can compare them directly.

Strategies
----------
naive
    Recursive splitter only. Whatever falls in the chunk is what gets
    embedded. Anaphora ("this browning happens at...") embeds with no anchor
    to the topic word — the failure mode this lesson is built to bite.

contextual
    For each chunk, an LLM generates a 50-100 token blurb describing where
    the chunk sits inside its source document. The blurb is prepended to
    the chunk before embedding AND before BM25 indexing. The pronouns get a
    visible antecedent and keyword search picks up the topic words too.
    Original recipe: https://www.anthropic.com/news/contextual-retrieval

parent
    Two collections per parent doc — small "child" chunks for precise
    retrieval, larger "parent" chunks for generation. We index the children;
    at query time we hydrate the matched child(ren) up to their parent(s).
    The child gets the right hit, the parent gives the LLM enough surrounding
    text to answer well.

late
    Single Jina v3 call with `late_chunking=true`. We pre-split into chunks
    and pass them as a list — Jina embeds them in full-document context
    (long-context attention sees all chunks at once) then mean-pools per
    chunk. Each chunk's vector already "knows about" the rest of the
    document. No LLM needed; bounded by Jina v3's 8k-token context.

Production matrix
-----------------
    contextual : best general-purpose; dense docs with anaphora; LLM budget OK
    parent     : hierarchical text — legal, technical specs, books w/ chapters
    late       : small-medium docs that fit 8k; want zero LLM cost; technical
                 / legal where context-loss is fatal
    naive      : tiny self-contained chunks (FAQ items), simple corpora,
                 prototypes
"""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import requests

from retrieval import (
    Chunk,
    Document,
    chunk_recursive,
    embed_passages,
    embed_passages_late_chunking,
    get_or_create_collection,
    ingest_chunks,
    load_corpus,
)


HERE = Path(__file__).parent

GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODEL = "llama-3.1-8b-instant"

VALID_STRATEGIES = ("naive", "contextual", "parent", "late")


# Each strategy's Chroma path + collection name.
STRATEGY_CONFIG = {
    "naive":      {"path": str(HERE / "chroma_data_naive"),      "name": "naive_chunks"},
    "contextual": {"path": str(HERE / "chroma_data_contextual"), "name": "contextual_chunks"},
    "parent":     {"path": str(HERE / "chroma_data_parent"),     "name": "parent_children"},
    "late":       {"path": str(HERE / "chroma_data_late"),       "name": "late_chunks"},
}

# Parent-doc retrieval collection names (parent hierarchy lives in two collections).
PARENT_CHILDREN_NAME = "parent_children"
PARENT_PARENTS_NAME = "parent_parents"


# Anthropic's exact published prompt.
# https://www.anthropic.com/news/contextual-retrieval
CONTEXTUAL_PROMPT = """<document>
{whole_doc}
</document>

Here is the chunk we want to situate within the whole document:
<chunk>
{chunk}
</chunk>

Please give a short succinct context to situate this chunk within the overall document for the purposes of improving search retrieval of the chunk. Answer ONLY with the succinct context and nothing else."""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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
                    "model": GROQ_MODEL,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": temperature,
                },
                timeout=60,
            )
            if response.status_code == 429:
                retry_after = response.headers.get("retry-after")
                wait = float(retry_after) if retry_after else (8.0 * (attempt + 1))
                last_err = f"429 (retry-after={retry_after}, body={response.text[:200]})"
                time.sleep(min(wait + 1.5, 65.0))
                continue
            response.raise_for_status()
            return response.json()["choices"][0]["message"]["content"].strip()
        except Exception as exc:
            last_err = repr(exc)
            if attempt < retries:
                time.sleep(2.0 + 2.0 * attempt)
    raise RuntimeError(f"Groq call failed after retries: {last_err}")


# ---------------------------------------------------------------------------
# Strategy 1 — naive
# ---------------------------------------------------------------------------


def _build_naive_chunks(docs: list[Document]) -> list[Chunk]:
    out: list[Chunk] = []
    for d in docs:
        pieces = chunk_recursive(d.text)
        cursor = 0
        for idx, text in enumerate(pieces):
            probe = text.lstrip()[:40]
            start = d.text.find(probe, cursor) if probe else cursor
            if start == -1:
                start = cursor
            end = start + len(text)
            cursor = max(cursor, end - 1)
            out.append(Chunk(
                chunk_id=f"{d.doc_id}::{idx:03d}",
                text=text,
                source=d.source,
                doc_id=d.doc_id,
                chunk_index=idx,
                metadata={
                    "corpus": d.corpus,
                    "char_start": start,
                    "char_end": end,
                },
            ))
    return out


def index_naive(docs: list[Document]):
    cfg = STRATEGY_CONFIG["naive"]
    collection = get_or_create_collection(cfg["path"], cfg["name"])
    if collection.count() > 0:
        return collection
    chunks = _build_naive_chunks(docs)
    embeddings = embed_passages([c.text for c in chunks])
    ingest_chunks(collection, chunks, embeddings)
    return collection


# ---------------------------------------------------------------------------
# Strategy 2 — contextual
# ---------------------------------------------------------------------------


def _generate_context(whole_doc: str, chunk: str) -> str:
    """One LLM call → 50-100 token blurb describing where this chunk sits.

    Cost note (symbolic — see tour step 5):
      Anthropic recommends Claude Haiku here. With prompt caching, the source
      doc is sent ONCE as a cached prefix and read at 0.10x input price for
      the N chunks within that doc. This is what makes the technique cheap
      at scale ($1/M doc tokens on a 200-page book at ~8k chunks).
      Groq Llama-3.3-70B has automatic prefix caching too; on our 5+4 docs
      the savings are negligible — the technique scales the same way.
    """
    prompt = CONTEXTUAL_PROMPT.format(whole_doc=whole_doc, chunk=chunk)
    return _groq_chat(prompt, temperature=0.0)


CONTEXT_CACHE_PATH = HERE / ".context_cache.json"


def _load_context_cache() -> dict[str, str]:
    if CONTEXT_CACHE_PATH.exists():
        import json
        return json.loads(CONTEXT_CACHE_PATH.read_text())
    return {}


def _save_context_cache(cache: dict[str, str]) -> None:
    import json
    CONTEXT_CACHE_PATH.write_text(json.dumps(cache, indent=2))


def _build_contextual_chunks(docs: list[Document]) -> list[Chunk]:
    """Sequential generation with on-disk caching.

    Free-tier Groq has a tokens-per-minute window (~12k for 8B). At ~600 tokens
    per call, fan-out makes it harder not easier — we'd just hammer 429s. The
    cache makes restarts cheap so partial progress isn't lost.
    """
    naive = _build_naive_chunks(docs)
    doc_text_by_id = {d.doc_id: d.text for d in docs}
    cache = _load_context_cache()

    contexts: dict[str, str] = dict(cache)
    todo = [c for c in naive if c.chunk_id not in contexts]
    print(f"  [contextual] {len(naive)} chunks total, {len(todo)} to generate "
          f"({len(contexts)} cached)")

    for i, c in enumerate(todo, start=1):
        whole_doc = doc_text_by_id[c.doc_id]
        ctx = _generate_context(whole_doc, c.text)
        contexts[c.chunk_id] = ctx
        if i % 5 == 0 or i == len(todo):
            _save_context_cache(contexts)
            print(f"  [contextual] generated {i}/{len(todo)}")
        time.sleep(0.5)  # gentle pacing under the per-minute limit

    _save_context_cache(contexts)

    contextual: list[Chunk] = []
    for c in naive:
        ctx = contexts[c.chunk_id]
        contextual.append(Chunk(
            chunk_id=c.chunk_id,
            text=f"{ctx}\n\n{c.text}",  # prepend for embedding AND BM25
            source=c.source,
            doc_id=c.doc_id,
            chunk_index=c.chunk_index,
            metadata={
                **c.metadata,
                "prepended_context": ctx,
                "original_chunk": c.text,
            },
        ))
    return contextual


def index_contextual(docs: list[Document]):
    cfg = STRATEGY_CONFIG["contextual"]
    collection = get_or_create_collection(cfg["path"], cfg["name"])
    if collection.count() > 0:
        return collection
    chunks = _build_contextual_chunks(docs)
    # Note: c.text is already "[CONTEXT]\n\n[ORIGINAL CHUNK]" — embed that.
    embeddings = embed_passages([c.text for c in chunks])
    ingest_chunks(collection, chunks, embeddings)
    return collection


# ---------------------------------------------------------------------------
# Strategy 3 — parent-doc retrieval
# ---------------------------------------------------------------------------


PARENT_SIZE = 1500
CHILD_SIZE = 300


@dataclass
class ParentChild:
    parent_id: str
    parent_text: str
    children: list[Chunk]


def _build_parent_children(docs: list[Document]) -> list[ParentChild]:
    out: list[ParentChild] = []
    for d in docs:
        parents = chunk_recursive(d.text, chunk_size=PARENT_SIZE, overlap=0)
        for p_idx, p_text in enumerate(parents):
            parent_id = f"{d.doc_id}::P{p_idx:03d}"
            child_pieces = chunk_recursive(p_text, chunk_size=CHILD_SIZE, overlap=40)
            children: list[Chunk] = []
            for c_idx, c_text in enumerate(child_pieces):
                children.append(Chunk(
                    chunk_id=f"{parent_id}::C{c_idx:03d}",
                    text=c_text,
                    source=d.source,
                    doc_id=d.doc_id,
                    chunk_index=c_idx,
                    metadata={
                        "corpus": d.corpus,
                        "parent_chunk_id": parent_id,
                    },
                ))
            out.append(ParentChild(
                parent_id=parent_id, parent_text=p_text, children=children,
            ))
    return out


def index_parent(docs: list[Document]):
    """Index small children for precision; keep parents in a sidecar collection
    so search_parent can hydrate child→parent at query time.
    """
    cfg = STRATEGY_CONFIG["parent"]
    children_coll = get_or_create_collection(cfg["path"], PARENT_CHILDREN_NAME)
    parents_coll = get_or_create_collection(cfg["path"], PARENT_PARENTS_NAME)
    if children_coll.count() > 0 and parents_coll.count() > 0:
        return children_coll  # primary handle returned; eval/search hits parents_coll lazily

    family = _build_parent_children(docs)

    # Children — embed and add.
    all_children: list[Chunk] = [c for fam in family for c in fam.children]
    if all_children and children_coll.count() == 0:
        embeddings = embed_passages([c.text for c in all_children])
        ingest_chunks(children_coll, all_children, embeddings)

    # Parents — store text only, no embeddings needed (we never search them).
    if parents_coll.count() == 0:
        parent_ids = [fam.parent_id for fam in family]
        parent_texts = [fam.parent_text for fam in family]
        parent_metas = []
        for fam in family:
            doc_id = fam.parent_id.split("::P")[0]
            parent_metas.append({
                "doc_id": doc_id,
                "source": next(d.source for d in docs if d.doc_id == doc_id),
                "parent_chunk_id": fam.parent_id,
            })
        # Chroma needs an embedding; use a zero placeholder — we only ever .get()
        # parents by id, never query them.
        placeholder = [[0.0] * 1024 for _ in parent_ids]
        parents_coll.add(
            ids=parent_ids,
            documents=parent_texts,
            embeddings=placeholder,
            metadatas=parent_metas,
        )
    return children_coll


def search_parent(query: str, top_k: int = 5) -> list[tuple[str, str, float]]:
    """Search children, dedup parent ids, return (parent_id, parent_text, score).

    The score on each parent is the best score among its matched children.
    """
    cfg = STRATEGY_CONFIG["parent"]
    children_coll = get_or_create_collection(cfg["path"], PARENT_CHILDREN_NAME)
    parents_coll = get_or_create_collection(cfg["path"], PARENT_PARENTS_NAME)

    from retrieval import embed_query
    qvec = embed_query(query)
    # Overfetch children; one parent may swallow many children.
    res = children_coll.query(query_embeddings=[qvec], n_results=top_k * 4)
    child_ids = res["ids"][0]
    distances = res["distances"][0]
    metadatas = res["metadatas"][0]

    seen: dict[str, float] = {}
    order: list[str] = []
    for cid, dist, meta in zip(child_ids, distances, metadatas):
        pid = meta["parent_chunk_id"]
        score = 1.0 - float(dist)
        if pid not in seen:
            seen[pid] = score
            order.append(pid)
        else:
            seen[pid] = max(seen[pid], score)
        if len(order) >= top_k:
            break

    parents_data = parents_coll.get(ids=order)
    pid_to_text = {pid: doc for pid, doc in zip(parents_data["ids"], parents_data["documents"])}
    return [(pid, pid_to_text[pid], seen[pid]) for pid in order]


# ---------------------------------------------------------------------------
# Strategy 4 — late chunking (Jina v3)
# ---------------------------------------------------------------------------


def _build_late_chunks(docs: list[Document]) -> tuple[list[Chunk], list[list[float]]]:
    """One Jina call per document, with `late_chunking=true` and pre-split
    chunks. Returned vectors have full-doc context already mixed in.
    """
    all_chunks: list[Chunk] = []
    all_embeddings: list[list[float]] = []

    for d in docs:
        pieces = chunk_recursive(d.text)
        if not pieces:
            continue
        # Late chunking: pass the splits — Jina sees them all at once and
        # mean-pools per chunk after long-context attention has run over
        # the concatenated input.
        embeddings = embed_passages_late_chunking(pieces)
        cursor = 0
        for idx, text in enumerate(pieces):
            probe = text.lstrip()[:40]
            start = d.text.find(probe, cursor) if probe else cursor
            if start == -1:
                start = cursor
            end = start + len(text)
            cursor = max(cursor, end - 1)
            all_chunks.append(Chunk(
                chunk_id=f"{d.doc_id}::{idx:03d}",
                text=text,
                source=d.source,
                doc_id=d.doc_id,
                chunk_index=idx,
                metadata={
                    "corpus": d.corpus,
                    "char_start": start,
                    "char_end": end,
                    "was_late_chunked": True,
                },
            ))
            all_embeddings.append(embeddings[idx])
    return all_chunks, all_embeddings


def index_late(docs: list[Document]):
    cfg = STRATEGY_CONFIG["late"]
    collection = get_or_create_collection(cfg["path"], cfg["name"])
    if collection.count() > 0:
        return collection
    chunks, embeddings = _build_late_chunks(docs)
    ingest_chunks(collection, chunks, embeddings)
    return collection


# ---------------------------------------------------------------------------
# Dispatch
# ---------------------------------------------------------------------------


def index_with_strategy(strategy: str, docs: list[Document] | None = None):
    """Single entry point — pick a strategy, build (or reuse) its index.

    Returns the Chroma `collection` for naive / contextual / late, or the
    children collection for parent (search_parent uses both internally).
    """
    if strategy not in VALID_STRATEGIES:
        raise ValueError(f"unknown strategy: {strategy!r}")
    if docs is None:
        docs = load_corpus()
    return {
        "naive":      index_naive,
        "contextual": index_contextual,
        "parent":     index_parent,
        "late":       index_late,
    }[strategy](docs)
