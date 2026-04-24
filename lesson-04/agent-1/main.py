import argparse
import os
import re
import sys
from pathlib import Path

import chromadb
import requests

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).parent / ".env")
except ImportError:
    pass

try:
    from groq import Groq
except ImportError:
    Groq = None


DOCS_DIR = Path(__file__).parent / "data" / "docs"
CHROMA_PATH = str(Path(__file__).parent / "chroma_data")
COLLECTION_NAME = "nimbus_docs"

JINA_URL = "https://api.jina.ai/v1/embeddings"
JINA_MODEL = "jina-embeddings-v3"
DEFAULT_LLM = "llama-3.3-70b-versatile"


# ------------------------------------------------------------------
# Corpus loading
# ------------------------------------------------------------------

def load_docs(docs_dir):
    docs_dir = Path(docs_dir)
    docs = []
    for md in sorted(docs_dir.glob("*.md")):
        docs.append({
            "doc_id": md.stem,
            "source": md.name,
            "text": md.read_text(encoding="utf-8"),
        })
    return docs


# ------------------------------------------------------------------
# Chunking — recursive character chunking with greedy merge + overlap
# ------------------------------------------------------------------

def chunk_recursive(text, chunk_size=500, overlap=80, separators=None):
    if separators is None:
        separators = ["\n\n", "\n", ". ", " ", ""]

    def split(s, seps):
        if len(s) <= chunk_size:
            return [s]
        for i, sep in enumerate(seps):
            if sep == "":
                return [s[j:j + chunk_size] for j in range(0, len(s), chunk_size)]
            if sep in s:
                parts = s.split(sep)
                rebuilt = []
                for p in parts:
                    if len(p) <= chunk_size:
                        rebuilt.append(p)
                    else:
                        rebuilt.extend(split(p, seps[i + 1:]))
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

    raw = split(text, separators)

    chunks = []
    for i, piece in enumerate(raw):
        if i > 0 and overlap > 0:
            tail = raw[i - 1][-overlap:]
            chunks.append(tail + piece)
        else:
            chunks.append(piece)
    return chunks


# ------------------------------------------------------------------
# Embeddings — Jina v3, asymmetric (passage vs query)
# ------------------------------------------------------------------

def _jina_embed(texts, task):
    if not os.environ.get("JINA_API_KEY"):
        raise RuntimeError(
            "JINA_API_KEY is not set. Put it in your shell or a .env file in this folder."
        )
    response = requests.post(
        JINA_URL,
        headers={"Authorization": f"Bearer {os.environ['JINA_API_KEY']}"},
        json={"model": JINA_MODEL, "task": task, "input": texts},
        timeout=60,
    )
    response.raise_for_status()
    return [item["embedding"] for item in response.json()["data"]]


def embed_passages(texts, batch_size=32):
    out = []
    for i in range(0, len(texts), batch_size):
        out.extend(_jina_embed(texts[i:i + batch_size], task="retrieval.passage"))
    return out


def embed_query(query):
    return _jina_embed([query], task="retrieval.query")[0]


# ------------------------------------------------------------------
# Vector store
# ------------------------------------------------------------------

def get_or_create_collection(path=CHROMA_PATH, name=COLLECTION_NAME):
    client = chromadb.PersistentClient(path=path)
    return client.get_or_create_collection(
        name=name,
        metadata={"hnsw:space": "cosine"},
    )


def ingest(collection, docs):
    if collection.count() > 0:
        return 0

    ids, embeddings, documents, metadatas = [], [], [], []
    all_chunks = []
    for doc in docs:
        pieces = chunk_recursive(doc["text"], chunk_size=500, overlap=80)
        cursor = 0
        for chunk_index, piece in enumerate(pieces):
            start = doc["text"].find(piece.lstrip(), cursor)
            if start == -1:
                start = cursor
            end = start + len(piece)
            cursor = end
            all_chunks.append({
                "id": f"{doc['doc_id']}::{chunk_index:03d}",
                "text": piece,
                "source": doc["source"],
                "doc_id": doc["doc_id"],
                "chunk_index": chunk_index,
                "char_start": start,
                "char_end": end,
            })

    vectors = embed_passages([c["text"] for c in all_chunks])

    for c, v in zip(all_chunks, vectors):
        ids.append(c["id"])
        embeddings.append(v)
        documents.append(c["text"])
        metadatas.append({
            "source": c["source"],
            "doc_id": c["doc_id"],
            "chunk_index": c["chunk_index"],
            "char_start": c["char_start"],
            "char_end": c["char_end"],
        })

    collection.add(ids=ids, embeddings=embeddings, documents=documents, metadatas=metadatas)
    return len(ids)


# ------------------------------------------------------------------
# Retrieval
# ------------------------------------------------------------------

def retrieve(collection, query, k=5):
    qvec = embed_query(query)
    result = collection.query(query_embeddings=[qvec], n_results=k)

    hits = []
    for i in range(len(result["ids"][0])):
        distance = float(result["distances"][0][i])
        meta = result["metadatas"][0][i]
        hits.append({
            "text": result["documents"][0][i],
            "source": meta["source"],
            "doc_id": meta["doc_id"],
            "chunk_index": meta["chunk_index"],
            "distance": distance,
            "similarity": 1.0 - distance,
        })
    return hits


# ------------------------------------------------------------------
# Prompt construction — the sandwich
# ------------------------------------------------------------------

SYSTEM_PROMPT = """You are Nimbus Answerer, a documentation assistant.

RULES (follow all of them, always):
1. Answer ONLY using facts stated in the provided context. Do not use outside knowledge.
2. Every factual claim in your answer MUST be followed by a citation marker like [1] or [2] that points to the numbered source it came from.
3. If the context does not contain the answer, reply with exactly: "I don't know based on the provided context." Do not guess. Do not apologize at length.
4. Be concise. Prefer 1-4 sentences unless the user explicitly asks for more detail.
5. Do not invent sources, numbers, error codes, or plan names that are not in the context."""


def build_prompt(query, retrieved):
    context_blocks = []
    for i, hit in enumerate(retrieved, start=1):
        context_blocks.append(
            f"[{i}] source={hit['source']} chunk={hit['chunk_index']}\n{hit['text'].strip()}"
        )
    context = "\n\n".join(context_blocks)

    user_prompt = (
        "Context (numbered sources):\n"
        "----------------------------\n"
        f"{context}\n"
        "----------------------------\n\n"
        f"Question: {query}\n\n"
        "Remember: answer only from the context above, cite every claim with [n], "
        "and say \"I don't know based on the provided context.\" if the answer isn't there."
    )
    return SYSTEM_PROMPT, user_prompt


# ------------------------------------------------------------------
# Generation — Groq
# ------------------------------------------------------------------

def generate(system_prompt, user_prompt, model=DEFAULT_LLM):
    if Groq is None:
        raise RuntimeError("groq package is not installed. Run: pip install -r requirements.txt")
    if not os.environ.get("GROQ_API_KEY"):
        raise RuntimeError(
            "GROQ_API_KEY is not set. Get a free key at https://console.groq.com "
            "(no credit card required) and put it in your shell or a .env file."
        )

    client = Groq(api_key=os.environ["GROQ_API_KEY"])
    completion = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
    )
    return completion.choices[0].message.content.strip()


# ------------------------------------------------------------------
# Orchestration
# ------------------------------------------------------------------

def answer(query, collection, k=5):
    retrieved = retrieve(collection, query, k=k)
    system_prompt, user_prompt = build_prompt(query, retrieved)
    text = generate(system_prompt, user_prompt)
    return {
        "answer": text,
        "retrieved": retrieved,
        "sources": _cited_sources(text, retrieved),
    }


CITE_PATTERN = re.compile(r"\[(\d+)\]")


def _cited_sources(answer_text, retrieved):
    ids = sorted({int(m) for m in CITE_PATTERN.findall(answer_text)})
    cited = []
    for n in ids:
        if 1 <= n <= len(retrieved):
            cited.append({"n": n, **retrieved[n - 1]})
    return cited


def render(result):
    lines = [result["answer"], "", "Sources:"]
    cited = result["sources"] if result["sources"] else [
        {"n": i + 1, **h} for i, h in enumerate(result["retrieved"])
    ]
    label = "cited" if result["sources"] else "retrieved (no inline citations emitted)"
    lines[-1] = f"Sources ({label}):"
    for s in cited:
        lines.append(
            f"  [{s['n']}] {s['source']} (chunk #{s['chunk_index']}, similarity={s['similarity']:.2f})"
        )
    return "\n".join(lines)


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Lesson 4 — RAG over Nimbus docs.")
    parser.add_argument("query", help="Question to ask the Nimbus docs.")
    parser.add_argument("--k", type=int, default=5, help="Top-k chunks to retrieve.")
    parser.add_argument("--show-context", action="store_true",
                        help="Print the retrieved chunks before the answer.")
    args = parser.parse_args()

    try:
        collection = get_or_create_collection()
        docs = load_docs(DOCS_DIR)
        added = ingest(collection, docs)
        if added:
            print(f"[ingest] added {added} chunks from {len(docs)} docs\n")

        if args.show_context:
            retrieved = retrieve(collection, args.query, k=args.k)
            print("=== Retrieved context ===")
            for i, hit in enumerate(retrieved, start=1):
                snippet = hit["text"].strip().replace("\n", " ")[:220]
                print(f"[{i}] {hit['source']} chunk={hit['chunk_index']} "
                      f"sim={hit['similarity']:.2f}")
                print(f"    {snippet}{'...' if len(hit['text']) > 220 else ''}")
            print()

        result = answer(args.query, collection, k=args.k)
        print(render(result))
    except RuntimeError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
