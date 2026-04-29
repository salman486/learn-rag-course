"""Semantic cache — Chroma collection of past (query, answer) pairs.

Think of it as a librarian's memory. Someone asks "how long do I bake the lasagna" today;
tomorrow another guest asks "lasagna oven time". Same question, different words. The
embedding similarity is high, so the librarian hands back yesterday's answer instead
of doing the whole research dance again.

Threshold tuning is the entire game. Too low (0.85) and you serve the wrong cached
answer. Too high (0.99) and you almost never hit. 0.95 is a common starting point;
tune by replaying real traffic and watching the false-positive rate.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import chromadb


CACHE_COLLECTION_NAME = "q_cache"


@dataclass
class CacheHit:
    query: str
    answer: str
    score: float
    chunk_ids: list[str]


class SemanticCache:
    """Production semantic cache. Embed in, lookup, hit-or-miss, insert on miss."""

    def __init__(self, persist_dir: str, threshold: float = 0.95):
        self.persist_dir = persist_dir
        self.threshold = threshold
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(path=persist_dir)
        # Cosine space — Chroma returns distance = 1 - cos_sim, so we convert back below.
        self._coll = client.get_or_create_collection(
            name=CACHE_COLLECTION_NAME, metadata={"hnsw:space": "cosine"},
        )
        self._hit_count = 0
        self._miss_count = 0

    def lookup(self, query: str, query_embedding: list[float]) -> CacheHit | None:
        """Cosine-search the cache. Return the entry only if score >= threshold."""
        if self._coll.count() == 0:
            self._miss_count += 1
            return None
        result = self._coll.query(query_embeddings=[query_embedding], n_results=1)
        ids = result["ids"][0]
        if not ids:
            self._miss_count += 1
            return None
        distance = float(result["distances"][0][0])
        score = 1.0 - distance  # cosine similarity in [-1, 1], typically [0, 1] here
        if score < self.threshold:
            self._miss_count += 1
            return None

        meta = (result["metadatas"][0][0] or {})
        cached_query = result["documents"][0][0]
        chunk_ids_str = meta.get("chunk_ids", "[]")
        try:
            chunk_ids = json.loads(chunk_ids_str)
        except json.JSONDecodeError:
            chunk_ids = []
        self._hit_count += 1
        return CacheHit(
            query=cached_query,
            answer=meta.get("answer", ""),
            score=score,
            chunk_ids=chunk_ids,
        )

    def insert(
        self,
        query: str,
        query_embedding: list[float],
        answer: str,
        chunk_ids: list[str],
    ) -> str:
        """Store a fresh (query, answer) pair. Returns the new entry id."""
        entry_id = f"qc_{uuid.uuid4().hex[:12]}"
        self._coll.add(
            ids=[entry_id],
            documents=[query],
            embeddings=[query_embedding],
            metadatas=[{
                "answer": answer,
                "chunk_ids": json.dumps(chunk_ids),
                "ts": time.time(),
            }],
        )
        return entry_id

    def stats(self) -> dict:
        total = self._hit_count + self._miss_count
        return {
            "entries": self._coll.count(),
            "hits": self._hit_count,
            "misses": self._miss_count,
            "hit_rate": (self._hit_count / total) if total else 0.0,
        }

    def clear(self) -> None:
        """Drop and recreate the collection. Useful for the threshold demo + tests."""
        client = chromadb.PersistentClient(path=self.persist_dir)
        try:
            client.delete_collection(CACHE_COLLECTION_NAME)
        except Exception:
            pass
        self._coll = client.get_or_create_collection(
            name=CACHE_COLLECTION_NAME, metadata={"hnsw:space": "cosine"},
        )
        self._hit_count = 0
        self._miss_count = 0


# Threshold-tuning visibility demo — the false-positive footgun made concrete.
# Run: python lesson-10/agent-1/cache.py
if __name__ == "__main__":
    import os
    import sys

    sys.path.insert(0, str(Path(__file__).parent))
    from pipeline import embed_query  # uses Jina v3 from lesson-09

    if not os.environ.get("JINA_API_KEY"):
        print("JINA_API_KEY missing — skipping live demo.")
        sys.exit(0)

    tmp_dir = str(Path(__file__).parent / ".cache_demo")
    cache_loose = SemanticCache(tmp_dir, threshold=0.85)
    cache_loose.clear()

    seed_q = "how long do I bake the lasagna"
    seed_a = "Bake the lasagna for 35 minutes covered, then 10 minutes uncovered."
    seed_emb = embed_query(seed_q)
    cache_loose.insert(seed_q, seed_emb, seed_a, chunk_ids=["lasagna_chunk_4"])

    # Two near-but-different queries: one is a paraphrase, one is a different recipe entirely.
    paraphrase_q = "lasagna oven time"
    decoy_q = "how long do I bake the cookies"
    p_emb = embed_query(paraphrase_q)
    d_emb = embed_query(decoy_q)

    # Score each candidate against the seed (manual cosine via Chroma query).
    def score(emb):
        r = cache_loose._coll.query(query_embeddings=[emb], n_results=1)
        return 1.0 - float(r["distances"][0][0])

    p_score = score(p_emb)
    d_score = score(d_emb)

    print(f"Seed: {seed_q!r}")
    print(f"  paraphrase {paraphrase_q!r} -> cosine {p_score:.3f}")
    print(f"  decoy      {decoy_q!r} -> cosine {d_score:.3f}")

    print("\n-- threshold 0.85 (loose) --")
    print(f"  paraphrase hit? {cache_loose.lookup(paraphrase_q, p_emb) is not None}")
    print(f"  decoy hit?      {cache_loose.lookup(decoy_q, d_emb) is not None}")

    cache_strict = SemanticCache(tmp_dir, threshold=0.95)
    print("\n-- threshold 0.95 (strict) --")
    print(f"  paraphrase hit? {cache_strict.lookup(paraphrase_q, p_emb) is not None}")
    print(f"  decoy hit?      {cache_strict.lookup(decoy_q, d_emb) is not None}")
    print("\nNotice: paraphrase scores ~0.9 and the lasagna/cookies decoy scores ~0.6.")
    print("0.85 catches paraphrases AND keeps the decoy out — for THIS pair.")
    print("0.95 is too strict: it misses real paraphrases. The sweet spot is the")
    print("highest threshold where you still serve the paraphrases you care about.")
