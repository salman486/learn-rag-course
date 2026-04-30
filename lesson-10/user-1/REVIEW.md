# Lesson 10 Review — user-1 (cache.py + observe.py)

## Verdict: PASS WITH IMPROVEMENTS

Code is correct, idiomatic, and structurally on-par with the agent reference. The
improvements below are all production-hardening, not correctness bugs.

## Test results

`pytest lesson-10/user-1/tests/ -v` — **11/11 passing** in ~0.5s.

## Strengths

- **Stack-based span nesting is correct.** `Span.__exit__` only pops if the top
  matches `self.span_id` — that defensive check matters when exceptions reorder
  the stack mid-flight. Same pattern as the reference.
- **`clear()` reuses `self._client`** instead of spinning up a fresh
  `PersistentClient` like the agent reference does. Fewer file handles, same
  behavior — yours is actually cleaner here.
- **Chroma quirks documented in the module docstring** (cosine distance vs.
  similarity, scalar-only metadata, JSON-encoded `chunk_ids`). That's exactly
  the kind of "future-me will thank past-me" comment that earns its keep.
- **Hit/miss accounting is consistent** — every early-return path bumps
  `_miss_count`, no leaks.

## Improvements (matches inline comments)

1. **`TraceLogger` should be a context manager** (`observe.py:67`). Holds an
   open file handle but no `__enter__`/`__exit__`. Forgotten `close()` leaks the
   FD and may lose the last spans on interpreter exit. Real-world analogy: it's
   like a flight recorder that only saves the tape if you remember to press
   "stop" — at which point you've already missed half the production incidents.
2. **`Span.__exit__` doesn't protect against `_write` failures** (`observe.py:48`).
   If JSON-encoding a weird attribute (datetime, UUID, custom object) raises,
   the exception leaks out of the `with` block and shadows whatever the user
   was actually doing. Telemetry must never break the caller.
3. **`lookup` doesn't clamp `score`** (`cache.py:66`). With pathological inputs
   (zero-norm or NaN embedding) you can get negative or NaN scores that slip
   past threshold checks in subtle ways. `score = max(0.0, min(1.0, score))` is
   cheap insurance, plus a guard at the top of `lookup` for empty embeddings.
4. **Bare `except Exception: pass` in `clear()`** (`cache.py:117`) swallows
   permission errors and corrupt-collection signals — a classic "why is my
   cache empty" debugging black hole. Catch chromadb's specific NotFound, or at
   least log to stderr.

## One teaching moment

**Telemetry must never break the caller.** This is the #1 production rule for
observability code — your tracer, your metrics emitter, your log shipper. If
`_write` raises, the user's `with logger.start_span(...):` block crashes for a
reason that has nothing to do with their business logic, and now you're
debugging a "tracing-induced outage." Wrap the I/O, log to stderr, move on.
Same rule applies to drift detectors and cache writes: they're nice-to-haves
that should degrade silently, not load-bearing dependencies of the request path.

## Cross-lesson recurring-struggle scorecard

| # | Struggle | Status | Note |
|---|----------|--------|------|
| 1 | Module-level side effects | not surfaced | Both files are class-based with no top-level argparse/IO. Clean. |
| 2 | Function contracts (test-imports-are-the-spec) | not surfaced | Every name `tests/test_main.py` imports from `cache` / `observe` exists with the right shape. |
| 3 | Vectorized similarity | not surfaced | N/A for this lesson — Chroma handles the math. |
| 4 | Copy-paste hygiene | minor | No leftover imports or dead code from agent reference. The only "extra" is the `NOTES on Chroma quirks` docstring block, which is genuinely useful — keep it. |
| 5 | Runtime debugging intuition | not surfaced | Static review — habit can't be assessed from code alone. |

## Clean Version

`observe.py` got the My-Solution / Clean-Version treatment. Three changes:

1. `TraceLogger.__enter__`/`__exit__` so callers can use `with TraceLogger(path) as logger:`.
2. `_write` wrapped in try/except — failures go to stderr, not to the caller.
3. `json.dumps(..., default=str)` so a UUID or datetime attribute degrades
   gracefully instead of crashing the trace pipeline.

Original preserved under `# === My Solution ===`. All 11 tests still pass.
