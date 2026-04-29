"""Structured tracing — JSONL spans in OpenInference-compatible schema.

Think of a trace like a flight recorder. Every stage of the pipeline (retrieve,
rerank, generate, cache.lookup) drops a timestamped breadcrumb. Spans nest:
the root pipeline span is the parent of retrieve, retrieve is the parent of
embed_query, etc. When something goes wrong in production, you replay the
recorder.

We write JSONL so it's grep-friendly and tail-able. The attribute names match
OpenInference (input.value, output.value, retrieval.documents, llm.token_count.total)
which means Phoenix or LangSmith can ingest these traces with zero translation —
both consume OpenInference natively.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any


class Span:
    """A single timed unit of work. Use as a context manager."""

    def __init__(self, logger: "TraceLogger", name: str, parent_id: str | None):
        self.logger = logger
        self.span_id = f"sp_{uuid.uuid4().hex[:10]}"
        self.parent_id = parent_id
        self.name = name
        self.attributes: dict[str, Any] = {}
        self.events: list[dict[str, Any]] = []
        self.start_ts: float = 0.0
        self.end_ts: float = 0.0

    def __enter__(self) -> "Span":
        self.start_ts = time.time()
        self.logger._stack.append(self.span_id)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.end_ts = time.time()
        if self.logger._stack and self.logger._stack[-1] == self.span_id:
            self.logger._stack.pop()
        if exc_type is not None:
            self.set_attribute("error", repr(exc_val))
        self.logger._write(self)

    def set_attribute(self, key: str, value: Any) -> None:
        self.attributes[key] = value

    def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
        self.events.append({
            "name": name, "ts": time.time(), "attributes": attributes or {},
        })


class TraceLogger:
    """JSONL trace sink. One file, one line per span, one trace per pipeline run."""

    def __init__(self, log_path: str):
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self.trace_id = f"tr_{uuid.uuid4().hex[:12]}"
        self._stack: list[str] = []
        # Truncate-and-write — fresh file each run keeps the demo readable.
        self._fh = self.log_path.open("w", encoding="utf-8")

    def new_trace(self) -> str:
        """Start a fresh trace_id (one per pipeline run / per query)."""
        self.trace_id = f"tr_{uuid.uuid4().hex[:12]}"
        self._stack = []
        return self.trace_id

    def start_span(self, name: str, parent_id: str | None = None) -> Span:
        if parent_id is None and self._stack:
            parent_id = self._stack[-1]
        return Span(self, name, parent_id)

    def _write(self, span: Span) -> None:
        record = {
            "trace_id": self.trace_id,
            "span_id": span.span_id,
            "parent_id": span.parent_id,
            "name": span.name,
            "start_ts": span.start_ts,
            "end_ts": span.end_ts,
            "duration_ms": int((span.end_ts - span.start_ts) * 1000),
            "attributes": span.attributes,
            "events": span.events,
        }
        self._fh.write(json.dumps(record) + "\n")
        self._fh.flush()

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()


def instrument_pipeline(
    logger: TraceLogger,
    run_fn,
    cache=None,
    drift_detector=None,
    embed_fn=None,
):
    """Wrap a pipeline-run callable with retrieve/rerank/generate/cache spans.

    run_fn(query: str) -> dict — must return {answer, chunk_ids, contexts, latency_s}.

    The wrapper is what makes the pipeline observable. Without it the pipeline runs
    fine; with it, you get a JSONL trace per query that Phoenix or LangSmith can
    render as a flame chart.
    """

    def wrapped(query: str) -> dict:
        logger.new_trace()
        with logger.start_span("pipeline.run") as root:
            root.set_attribute("input.value", query)

            # Embed once and reuse for cache + drift — saves a Jina call.
            q_emb = None
            if embed_fn is not None:
                with logger.start_span("embed.query") as s_emb:
                    q_emb = embed_fn(query)
                    s_emb.set_attribute("embedding.dim", len(q_emb))

            if cache is not None and q_emb is not None:
                with logger.start_span("cache.lookup") as s_cache:
                    hit = cache.lookup(query, q_emb)
                    s_cache.set_attribute("cache.threshold", cache.threshold)
                    if hit is not None:
                        s_cache.set_attribute("cache.hit", True)
                        s_cache.set_attribute("cache.score", hit.score)
                        s_cache.add_event("cache.hit", {"score": hit.score})
                        root.set_attribute("output.value", hit.answer)
                        root.set_attribute("cache.hit", True)
                        if drift_detector is not None:
                            drift_detector.observe(q_emb)
                        return {
                            "answer": hit.answer,
                            "chunk_ids": hit.chunk_ids,
                            "contexts": [],
                            "latency_s": 0.0,
                            "cache_hit": True,
                        }
                    s_cache.set_attribute("cache.hit", False)
                    s_cache.add_event("cache.miss")

            # Cache miss path — do the real work, then store.
            with logger.start_span("retrieve_rerank_generate") as s_run:
                result = run_fn(query)
                s_run.set_attribute("retrieval.documents", result.get("chunk_ids", []))
                s_run.set_attribute("llm.latency_s", result.get("latency_s", 0.0))

            if cache is not None and q_emb is not None:
                with logger.start_span("cache.insert"):
                    cache.insert(query, q_emb, result["answer"], result["chunk_ids"])

            if drift_detector is not None and q_emb is not None:
                drift_detector.observe(q_emb)

            root.set_attribute("output.value", result.get("answer", ""))
            root.set_attribute("cache.hit", False)
            return {**result, "cache_hit": False}

    return wrapped
