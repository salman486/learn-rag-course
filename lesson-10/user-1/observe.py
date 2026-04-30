"""Structured trace logger — JSONL spans in OpenInference-compatible schema.

Spans nest like a flame chart: pipeline.run is the root, retrieve / cache.lookup
/ generate are children. Every stage drops a timestamped breadcrumb. When a
production query goes wrong, you replay the recorder.

OpenInference attribute names (input.value, retrieval.documents,
llm.token_count.total, cache.hit, cache.score) are what Phoenix and LangSmith
ingest natively — write them once, view in either UI.

Implementation note: nested spans require a stack. start_span() inside another
start_span() looks at logger._stack[-1] to find its parent.
"""

from __future__ import annotations

import json
import sys
import time
import uuid
from pathlib import Path
from typing import Any


# === My Solution ===
# class Span:
#     """A single timed unit. Use as a context manager: `with logger.start_span(...) as s:`."""
#
#     def __init__(self, logger: "TraceLogger", name: str, parent_id: str | None):
#         self.logger = logger
#         self.name = name
#         self.parent_id = parent_id
#         self.span_id = f"sp_{uuid.uuid4().hex[:10]}"
#         self.attributes: dict[str, Any] = {}
#         self.events: list[dict[str, Any]] = []
#         self.start_ts: float = 0.0
#         self.end_ts: float = 0.0
#
#     def __enter__(self) -> "Span":
#         self.start_ts = time.time()
#         self.logger._stack.append(self.span_id)
#         return self
#
#     def __exit__(self, exc_type, exc_val, exc_tb) -> None:
#         self.end_ts = time.time()
#         if self.logger._stack and self.logger._stack[-1] == self.span_id:
#             self.logger._stack.pop()
#         if exc_type is not None:
#             self.set_attribute("error", repr(exc_val))
#         self.logger._write(self)
#
#     def set_attribute(self, key: str, value: Any) -> None:
#         self.attributes[key] = value
#
#     def add_event(self, name: str, attributes: dict[str, Any] | None = None) -> None:
#         self.events.append({
#             "name": name, "ts": time.time(), "attributes": attributes or {},
#         })
#
#
# class TraceLogger:
#     """JSONL trace sink. One file, one line per span, one trace per pipeline run."""
#
#     def __init__(self, log_path: str):
#         self.log_path = Path(log_path)
#         self.log_path.parent.mkdir(parents=True, exist_ok=True)
#         self.trace_id = f"tr_{uuid.uuid4().hex[:12]}"
#         self._stack: list[str] = []
#         self._fh = self.log_path.open("w", encoding="utf-8")
#
#     def new_trace(self) -> str:
#         self.trace_id = f"tr_{uuid.uuid4().hex[:12]}"
#         self._stack = []
#         return self.trace_id
#
#     def start_span(self, name: str, parent_id: str | None = None) -> Span:
#         if parent_id is None and self._stack:
#             parent_id = self._stack[-1]
#         return Span(self, name, parent_id)
#
#     def _write(self, span: Span) -> None:
#         record = {
#             "trace_id": self.trace_id,
#             "span_id": span.span_id,
#             "parent_id": span.parent_id,
#             "name": span.name,
#             "start_ts": span.start_ts,
#             "end_ts": span.end_ts,
#             "duration_ms": int((span.end_ts - span.start_ts) * 1000),
#             "attributes": span.attributes,
#             "events": span.events,
#         }
#         self._fh.write(json.dumps(record) + "\n")
#         self._fh.flush()
#
#     def close(self) -> None:
#         if not self._fh.closed:
#             self._fh.close()


# === Clean Version ===
# What changed:
#   1. TraceLogger is now a context manager (__enter__/__exit__) — callers can
#      `with TraceLogger(path) as logger:` and the file handle closes deterministically.
#   2. _write is wrapped in try/except — a tracing failure (disk full, weird
#      attribute that won't JSON-encode) now logs to stderr instead of leaking
#      out of the user's `with` block and shadowing their real exception.
#      Tracing must never break the caller.
#   3. json.dumps gets default=str so non-serializable attributes (datetime,
#      UUID, custom objects) degrade gracefully instead of crashing the span.

class Span:
    """A single timed unit. Use as a context manager: `with logger.start_span(...) as s:`."""

    def __init__(self, logger: "TraceLogger", name: str, parent_id: str | None):
        self.logger = logger
        self.name = name
        self.parent_id = parent_id
        self.span_id = f"sp_{uuid.uuid4().hex[:10]}"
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
        self._fh = self.log_path.open("w", encoding="utf-8")

    def __enter__(self) -> "TraceLogger":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def new_trace(self) -> str:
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
        try:
            # default=str: a span attribute being a UUID or datetime should not
            # crash the trace pipeline.
            self._fh.write(json.dumps(record, default=str) + "\n")
            self._fh.flush()
        except Exception as e:  # noqa: BLE001 — telemetry must never break the caller
            print(f"[TraceLogger] failed to write span {span.span_id}: {e!r}", file=sys.stderr)

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()
