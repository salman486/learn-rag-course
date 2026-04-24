"""Cooking-Assistant RAG — lesson 4 challenge.

Spec contract:
    The test file's `from main import (...)` list is your interface contract.
    Every name listed there must exist as a module-level function with the
    exact signature in its docstring. Read the tests BEFORE writing code.

Stack (same as lesson-04/agent-1, different corpus):
    - Jina v3 embeddings (asymmetric: retrieval.passage / retrieval.query)
    - Chroma PersistentClient for the vector store
    - Groq chat completions (llama-3.3-70b-versatile) for generation
    - Inline [n] citations, abstention on missing context, sandwich prompt

The corpus lives in `data/recipes/` — 5 hand-written recipe markdown files.
The eval set lives in `eval_set.json`.
"""

import argparse
import os
import re
from pathlib import Path

import chromadb
import requests
from dotenv import load_dotenv
from groq import Groq

load_dotenv()


ABSTENTION_PHRASE = "This question is outside of my learning scope"
CITATION_REGEX = re.compile(r"\[(\d+)\]")


# ------------------------------------------------------------------
# Corpus loading
# ------------------------------------------------------------------

def load_recipes(recipes_dir: str = "data/recipes") -> list[dict]:
    """Load every `*.md` file under `recipes_dir`."""
    paths = sorted(Path(recipes_dir).glob("*.md"))
    recipes = []
    for p in paths:
        recipes.append({
            "recipe_id": p.stem,
            "source": p.name,
            "text": p.read_text(encoding="utf-8"),
        })
    return recipes


# ------------------------------------------------------------------
# Chunking
# ------------------------------------------------------------------

def chunk_recursive(
    text: str,
    chunk_size: int = 500,
    overlap: int = 80,
    separators: list[str] = None,
) -> list[str]:
    """Recursive character chunking with greedy merge + overlap."""
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    def split_with_separator(s, seps):
        if len(s) <= chunk_size:
            return [s]
        for idx, sep in enumerate(seps):
            if sep == "":
                return [s[i:i + chunk_size] for i in range(0, len(s), chunk_size)]
            if sep in s:
                parts = s.split(sep)
                rebuilt = []
                for p in parts:
                    if len(p) <= chunk_size:
                        rebuilt.append(p)
                    else:
                        rebuilt.extend(split_with_separator(p, seps[idx + 1:]))
                merged, buf = [], ""
                for p in rebuilt:
                    candidate = (buf + sep + p) if buf else p
                    if len(candidate) <= chunk_size:
                        buf = candidate
                    else:
                        if buf:
                            merged.append(buf)
                        buf = p
                if buf:
                    merged.append(buf)
                return merged
        return [s]

    raw_chunks = split_with_separator(text, separators)

    chunks = []
    for i, piece in enumerate(raw_chunks):
        if i > 0 and overlap > 0:
            prev_tail = raw_chunks[i - 1][-overlap:]
            piece = prev_tail + piece
        if piece.strip():
            chunks.append(piece)
    return chunks


# ------------------------------------------------------------------
# Embeddings — Jina v3, asymmetric
# ------------------------------------------------------------------

def _jina_embed(texts: list[str], task: str) -> list[list[float]]:
    response = requests.post(
        "https://api.jina.ai/v1/embeddings",
        headers={
            "Authorization": f"Bearer {os.environ['JINA_API_KEY']}",
            "Content-Type": "application/json",
        },
        json={
            "model": "jina-embeddings-v3",
            "task": task,
            "input": texts,
        },
        timeout=60,
    )
    response.raise_for_status()
    return [row["embedding"] for row in response.json()["data"]]


def embed_passages(texts: list[str]) -> list[list[float]]:
    """Embed passages with task='retrieval.passage'."""
    return _jina_embed(texts, task="retrieval.passage")


def embed_query(query: str) -> list[float]:
    """Embed a single query with task='retrieval.query'."""
    return _jina_embed([query], task="retrieval.query")[0]


# ------------------------------------------------------------------
# Vector store
# ------------------------------------------------------------------

def get_or_create_collection(path: str = "./chroma_data", name: str = "recipes"):
    """Return a persistent Chroma collection configured for cosine distance."""
    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


def ingest(collection, recipes: list[dict]) -> int:
    """Chunk, embed, and add every recipe to the collection. Idempotent."""
    if collection.count() > 0:
        return 0

    ids, documents, embeddings, metadatas = [], [], [], []
    total = 0
    for recipe in recipes:
        text = recipe["text"]
        chunks = chunk_recursive(text)
        if not chunks:
            continue
        chunk_embeddings = embed_passages(chunks)
        cursor = 0
        for idx, chunk in enumerate(chunks):
            # Recover char_start in the original text so metadata is honest.
            # We search from `cursor` forward to handle repeated fragments.
            probe = chunk.lstrip()[:40]
            start = text.find(probe, cursor) if probe else cursor
            if start == -1:
                start = cursor
            end = start + len(chunk)
            cursor = max(cursor, end - 1)

            ids.append(f"{recipe['recipe_id']}::{idx:03d}")
            documents.append(chunk)
            embeddings.append(chunk_embeddings[idx])
            metadatas.append({
                "source": recipe["source"],
                "recipe_id": recipe["recipe_id"],
                "chunk_index": idx,
                "char_start": start,
                "char_end": end,
            })
            total += 1

    if ids:
        collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas,
        )
    return total


# ------------------------------------------------------------------
# Retrieval
# ------------------------------------------------------------------

def retrieve(collection, query: str, k: int = 5) -> list[dict]:
    """Embed the query and return the top-k chunks."""
    qvec = embed_query(query)
    result = collection.query(query_embeddings=[qvec], n_results=k)

    docs = result["documents"][0]
    metas = result["metadatas"][0]
    distances = result["distances"][0]

    out = []
    for doc, meta, dist in zip(docs, metas, distances):
        out.append({
            "text": doc,
            "source": meta["source"],
            "recipe_id": meta["recipe_id"],
            "chunk_index": meta["chunk_index"],
            "distance": float(dist),
            "similarity": 1.0 - float(dist),
        })
    return out


# ------------------------------------------------------------------
# Prompt construction — the sandwich
# ------------------------------------------------------------------

def build_prompt(query: str, retrieved: list[dict]) -> tuple[str, str]:
    """Build (system_prompt, user_prompt) for the LLM — markdown sandwich."""
    system_prompt = (
        "You are a company recipe expert. Below is your recipe documentation.\n"
        "\n"
        "Rules:\n"
        "1. Answer ONLY using facts stated in the provided context. Do NOT use "
        "outside knowledge, cooking assumptions, or recipes from training data.\n"
        f'2. If the context does not contain the answer, reply with exactly: '
        f'"{ABSTENTION_PHRASE}"\n'
        "3. Every factual claim in your answer MUST be followed by a citation "
        "marker like [1] or [2] pointing to the numbered source it came from.\n"
        "4. Be concise — 2-4 sentences unless the user explicitly asks for more detail.\n"
        "5. Do not invent ingredients, quantities, cooking times, temperatures, "
        "yields, or serving sizes that are not in the context."
    )

    # User prompt: markdown-sectioned sandwich.
    source_blocks = []
    for i, hit in enumerate(retrieved, start=1):
        header = f"[{i}] (source: {hit['source']}, chunk {hit['chunk_index']})"
        source_blocks.append(f"{header}\n{hit['text'].strip()}")

    sources_text = "\n\n".join(source_blocks)

    reminder = (
        "Remember: answer only from the context above, cite every claim with [n], "
        f'and say "{ABSTENTION_PHRASE}" if the answer isn\'t there.'
    )

    user_prompt = (
        "## Context\n"
        "\n"
        f"{sources_text}\n"
        "\n"
        "## Question\n"
        "\n"
        f"{query}\n"
        "\n"
        "---\n"
        f"{reminder}"
    )

    return system_prompt, user_prompt


# ------------------------------------------------------------------
# Generation — Groq
# ------------------------------------------------------------------

def generate(
    system_prompt: str,
    user_prompt: str,
    model: str = "llama-3.3-70b-versatile",
    temperature: float = 0.1,
) -> str:
    """Call Groq chat completions with the given system + user prompts."""
    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=temperature,
    )
    return completion.choices[0].message.content.strip()


# ------------------------------------------------------------------
# Orchestration
# ------------------------------------------------------------------

def _cited_sources(answer_text: str, retrieved: list[dict]) -> list[dict]:
    """Extract [n] markers from `answer_text`, dedupe, preserve first-seen order.

    Returns the cited retrieved chunks, each annotated with its "n".
    """
    seen = []
    for m in CITATION_REGEX.finditer(answer_text):
        n = int(m.group(1))
        if 1 <= n <= len(retrieved) and n not in seen:
            seen.append(n)
    return [{"n": n, **retrieved[n - 1]} for n in seen]


def answer(query: str, collection, k: int = 5) -> dict:
    """End-to-end RAG: retrieve -> build prompt -> generate -> package."""
    retrieved = retrieve(collection, query, k=k)
    system_prompt, user_prompt = build_prompt(query, retrieved)
    answer_text = generate(system_prompt, user_prompt)
    sources = _cited_sources(answer_text, retrieved)
    return {
        "answer": answer_text,
        "sources": sources,
        "retrieved": retrieved,
    }


def render(result: dict) -> str:
    """Format an answer dict as a human-readable string."""
    answer_text = result["answer"]
    sources = result.get("sources") or []

    def _format_source(n, chunk):
        return (
            f"  [{n}] {chunk['source']} "
            f"(chunk #{chunk['chunk_index']}, similarity={chunk['similarity']:.2f})"
        )

    lines = [answer_text, ""]

    if sources:
        lines.append("Sources (cited):")
        for s in sources:
            lines.append(_format_source(s["n"], s))
    else:
        lines.append("Sources (retrieved):")
        for i, chunk in enumerate(result["retrieved"], start=1):
            lines.append(_format_source(i, chunk))

    return "\n".join(lines)


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def main():
    """CLI entry point. argparse lives inside main() on purpose."""
    parser = argparse.ArgumentParser(
        description="Cooking-Assistant RAG — ask a question about the recipe corpus."
    )
    parser.add_argument("query", help="The question to ask the assistant.")
    parser.add_argument("--k", type=int, default=5, help="Top-k retrieval window.")
    parser.add_argument(
        "--show-context",
        action="store_true",
        help="Print retrieved chunks before the answer.",
    )
    args = parser.parse_args()

    here = Path(__file__).parent
    recipes_dir = str(here / "data" / "recipes")

    collection = get_or_create_collection()
    recipes = load_recipes(recipes_dir)
    added = ingest(collection, recipes)
    if added:
        print(f"[ingest] added {added} chunks from {len(recipes)} recipes\n")

    if args.show_context:
        hits = retrieve(collection, args.query, k=args.k)
        print("=== Retrieved context ===")
        for i, h in enumerate(hits, start=1):
            preview = h["text"].replace("\n", " ")[:200]
            print(
                f"[{i}] {h['source']} chunk={h['chunk_index']} "
                f"sim={h['similarity']:.2f}\n    {preview}..."
            )
        print()

    result = answer(args.query, collection, k=args.k)
    print(render(result))


if __name__ == "__main__":
    main()
