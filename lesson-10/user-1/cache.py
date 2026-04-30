"""Semantic cache — Chroma collection of past (query, answer) pairs.

Think of it as a librarian's memory. A user asks a question today; tomorrow
someone asks the same thing in different words. The embedding similarity is
high, so we hand back yesterday's answer instead of running the full pipeline
again.

Threshold tuning is the entire game:
  - Too low (0.85)  -> wrong cached answers leak through (false positives).
  - Too high (0.99) -> almost no hits, you save no money.
  - Sweet spot is the highest threshold where you still serve the paraphrases
    you care about. Tune by replaying real traffic.

NOTES on Chroma quirks:
  - Chroma stores DISTANCE (1 - cosine) when configured with hnsw:space=cosine.
    To get a similarity in [0, 1], compute `score = 1.0 - distance`.
  - Metadata MUST be scalars (str/int/float/bool). Stash list/dict via JSON.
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
    """Production semantic cache. Embed in -> lookup -> hit-or-miss -> insert on miss."""

    def __init__(self, persist_dir: str, threshold: float = 0.93):
        self.persist_dir = persist_dir
        self.threshold = threshold
        Path(persist_dir).mkdir(parents=True, exist_ok=True)
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._coll = self._client.get_or_create_collection(
            name=CACHE_COLLECTION_NAME, metadata={"hnsw:space": "cosine"},
        )
        self._hit_count = 0
        self._miss_count = 0

    def lookup(self, query: str, query_embedding: list[float]) -> CacheHit | None:
        if self._coll.count() == 0:
            self._miss_count += 1
            return None
        result = self._coll.query(query_embeddings=[query_embedding], n_results=1)
        ids = result["ids"][0]
        if not ids:
            self._miss_count += 1
            return None
        distance = float(result["distances"][0][0])
        score = 1.0 - distance
        if score < self.threshold:
            self._miss_count += 1
            return None

        meta = result["metadatas"][0][0] or {}
        cached_query = result["documents"][0][0]
        try:
            chunk_ids = json.loads(meta.get("chunk_ids", "[]"))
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
        try:
            self._client.delete_collection(CACHE_COLLECTION_NAME)
        except Exception:
            pass
        self._coll = self._client.get_or_create_collection(
            name=CACHE_COLLECTION_NAME, metadata={"hnsw:space": "cosine"},
        )
        self._hit_count = 0
        self._miss_count = 0
