# Lesson 10 — Production RAG Operations

The lesson 9 pipeline answers questions well. This lesson wraps a production
operations shell around it: caching, observability, drift detection, regression
gates, and the ground rules for shipping a new pipeline version.

Think of lesson 9 as the engine. Lesson 10 is the dashboard, the warning lights,
the seatbelt, and the inspection sticker that says "yes, this is safe to drive".

## What's new here (the five concepts)

1. **Semantic cache** — `cache.py`. A Chroma collection of past `(query, answer)`
   pairs. New queries get embedded and cosine-matched against the cache. If the
   match score is high enough, we skip the whole pipeline and return the cached
   answer. Threshold tuning is the entire game; see the live demo block at the
   bottom of `cache.py`.

2. **Structured tracing** — `trace.py`. Every stage emits a span (retrieve,
   rerank, generate, cache.lookup, cache.hit, cache.miss). We write JSONL using
   OpenInference attribute names. **Phoenix** (free, self-hosted, OpenTelemetry +
   UMAP embedding viz) and **LangSmith** (LangChain-native, nested traces) both
   ingest this schema directly — neither is required to run lesson 10.

3. **Embedding drift detection** — `drift.py`. We compare the centroid of a
   rolling window of incoming-query embeddings against the corpus centroid. When
   the cosine distance crosses a threshold and the warmup is past, we alert.
   Drift catches *distribution shift over time*, not single bad queries.

4. **CI regression gate** — `ci_eval.py`. Re-runs the golden set, scores it,
   writes `evals/{date}.json`, diffs against the last passing run, blocks the
   deploy if faithfulness drops more than 2 points OR falls below an absolute
   floor. Both checks together — either alone is a footgun.

5. **A/B / shadow testing** — covered in the tour, not as runnable code. The
   only valid win condition for shipping a new pipeline version is
   `(faithfulness_floor AND latency_budget AND cost_budget)`. Never one metric
   alone.

Threaded through the tour:

6. **Anthropic prompt caching** — `cache_control: {type: "ephemeral"}` on system
   prompts cuts cost 90%. Cache-write is 1.25x input cost, cache-read is 0.10x
   (90% off), 5-minute TTL by default, 1-hour TTL at 2x write cost.

## Layout

```
lesson-10/agent-1/
├── pipeline.py        # slim wrapper that imports lesson-09's pipeline
├── cache.py           # semantic cache (Chroma + cosine threshold)
├── trace.py           # OpenInference JSONL spans
├── drift.py           # rolling-window centroid divergence + alert
├── ci_eval.py         # golden gate + trend file + regression check
├── traffic.py         # synthetic 100-query stream + replay driver
├── main.py            # CLI orchestrator
├── data/
│   ├── traffic_replay.json   # 30 near-dup, 60 novel, 10 OOD
│   └── golden_set_5.json     # 5-query CI gate subset
└── tests/test_smoke.py       # 13 tests, no network
```

## Run it

```bash
source ../../.venv/bin/activate
pip install -r requirements.txt   # if you haven't already
pytest tests/ -x -q

# Mock run (no API keys needed) — shows orchestration only
python main.py --mock --limit 100

# Real run — needs JINA_API_KEY + GROQ_API_KEY in lesson-09/agent-1/.env
python main.py --limit 5

# Cache threshold demo (real Jina embeddings, no LLM call)
python cache.py

# CI gate (real pipeline, 5 golden queries)
python ci_eval.py
```

## Production rules to remember

- **Cache thresholds tune to your traffic, not your gut.** Replay real traffic,
  watch the false-hit rate, raise until it stops.
- **Trace before you optimize.** Without spans you're guessing which stage is
  slow. With spans you know.
- **Drift signals investigation, not auto-rollback.** A drift alert means
  "look at this batch", not "revert the pipeline".
- **Two gate checks, not one.** Floor protects against slow bleed; tolerance
  protects against sudden drop.
- **Win conditions are conjunctive.** A new version must beat OR match on
  faithfulness AND latency AND cost. Better on one, worse on another, is not
  shippable.
