# Lesson 10 — Production RAG Operations: Caching, Observability, and Drift

The final lesson. All the retrieval / chunking / rerank / eval primitives from lessons 1–9 are in the playbook; this one is **how to actually run it in production** without burning your wallet, going blind to failures, or shipping silent quality regressions.

## QA

### Q1 — What does it mean that OpenAI scores cluster around 0.45–0.55, and what is the actual max?

The mathematical max of cosine similarity is **1.0** for every embedding model — two identical vectors pointing the same direction. That ceiling is fixed. What changes between models is *how much of the 0-to-1 range they actually USE*.

**Jina v3 / BGE** — spread embeddings across most of the unit sphere. Paraphrases land near 0.85–0.95, unrelated pairs at 0.10–0.30. The score distribution is wide.

**OpenAI text-embedding-3-large** — packs everything into a narrow band in the middle of the range. Paraphrases at 0.45–0.55. Same-topic-but-different-question at 0.30–0.40. Unrelated pairs at 0.05–0.15. The ranking still works (more similar pairs still score higher), but the absolute numbers are compressed into a smaller slice of the available range.

**What max actually looks like for OpenAI text-embedding-3-large in practice:**

| Pair                                                         | Typical score |
|--------------------------------------------------------------|---------------|
| Byte-identical text                                          | ~0.95–1.0     |
| Strong paraphrase (different word order, same meaning)       | ~0.55–0.70    |
| Same recipe, different question                              | ~0.35–0.45    |
| Different recipe, same shape of question                     | ~0.30–0.40    |
| Unrelated within-domain                                      | ~0.20–0.30    |
| Fully out-of-domain                                          | ~0.05–0.15    |

You'll see > 0.95 only on byte-identical input. Real RAG traffic almost never goes above ~0.75.

**The technical reason — training objective.** Embedding models are trained with *contrastive learning*: pull positive pairs together, push negative pairs apart. The InfoNCE loss has a *temperature* parameter that controls how aggressively this happens. Higher temperature + harder negative mining (Jina v3, BGE) → embeddings spread far apart on the unit sphere → wide cosine range. Softer training (OpenAI's choice) → tighter cluster → compressed range. Same math, different sphere geometry.

**Production implication.** A 0.95 threshold tuned on Jina would catch near-paraphrases. The same 0.95 on OpenAI catches only byte-identical text — cache hit rate crashes to nearly zero. For OpenAI you'd use 0.55–0.65 for paraphrase-grade caching. "Always re-tune when you swap models" isn't paranoia — it's because the score scale literally moves under your feet.

**Diagnostic when you swap models.** Run 50 known-paraphrase pairs through both. Plot the score histograms side by side. The gap between "paraphrase peak" and "unrelated peak" is what you build the threshold against — not a number you read in a blog post.

**Gloss**

- **ceiling** — literally the top of a room. *Here*: the highest value a number can reach (1.0 for cosine).
- **packed / compressed** — literally squeezed into less space. *Here*: scores crammed into a narrow slice of the 0–1 line instead of spread across it.
- **band** — literally a strip (a frequency band, a watch band). *Here*: the operating range of cosine values a given model tends to produce.
- **knob** — literally a dial you turn. *Here*: a tunable parameter in the training loss (temperature) that controls embedding spread.

### Q2 — What is JSONL, how is it different from JSON, and why are we using it for traces?

**Simple difference.** A regular JSON file holds *one* document — an array or object wrapped in brackets:

```json
[{"event": "login", "ts": 100}, {"event": "click", "ts": 105}]
```

JSONL ("JSON Lines", also called NDJSON for "newline-delimited JSON") is *a sequence of JSON objects, one per line, no wrapping array*:

```
{"event": "login", "ts": 100}
{"event": "click", "ts": 105}
```

Each line is valid JSON. The file as a whole is NOT — no commas between lines, no `[` or `]`.

**The single biggest difference: appending.**

To add an entry to a JSON array, you have to read the whole file, parse it, append in memory, then rewrite the whole thing. The closing `]` is a structural commitment — you can't just glue bytes onto the end without breaking syntax.

JSONL has no such constraint. To add a new entry, you open the file in append mode and write one more line. `trace.py:93` is literally this:

```python
self._fh.write(json.dumps(record) + "\n")
```

Open once, keep open for the whole run, every span writes one more line as it finishes. Linear cost — the 1000th span is as cheap as the first.

**Three properties JSONL gives you that JSON doesn't:**

1. **Append-only mechanics** — O(1) append. Important for logs, traces, events.
2. **Streaming-friendly** — read line-by-line without loading the whole file into memory. A 10 GB JSONL trace processes fine on an 8 GB laptop. A 10 GB JSON array does not.
3. **Crash-resistant** — if the process dies mid-write, the file is parseable up to the last complete line. Lose at most one record. A half-written JSON array is invalid syntax — every byte before the crash becomes unreadable.

**Why tracing uses it specifically.**

OpenTelemetry, Phoenix, LangSmith, Langfuse — every observability tool consumes traces as a stream of spans. Some `tail -f` the file. Some run a watcher reading new lines as they appear. Some pipe JSONL through Kafka or an OTLP exporter. The common interface is "one span per line, write as it happens." A JSON array couldn't be consumed without first closing the file and rewrapping it. JSONL plugs straight in.

**Lesson 10 file-format choices:**

| File                       | Format | Why                                                    |
|----------------------------|--------|--------------------------------------------------------|
| `traces.jsonl`             | JSONL  | Spans written live as the pipeline runs (append-only) |
| `evals/{date}.json`        | JSON   | One eval snapshot per file, written and read whole    |
| `data/traffic_replay.json` | JSON   | Loaded once at startup, never appended                |

**Rule of thumb.** JSONL when data grows over time and is consumed as a stream (logs, events, traces, eval-trend files). JSON when data is a single document read/written all at once (configs, snapshots, golden sets, single results).

**The footgun.** A single corrupt line in JSONL doesn't break the rest — the parser skips it and keeps going. That's a feature for resilience but a footgun for silent data loss. Production parsers should log a warning on unparseable lines so corruption isn't invisible.

**Gloss**

- **wrapping** — literally a layer enclosing something. *Here*: the outer `[...]` brackets that turn a list of records into one document. JSONL strips them off.
- **structural commitment** — literally a load-bearing decision you can't easily undo. *Here*: once a JSON array's `]` is written, you can't append without rewriting.
- **streaming-friendly** — works with code that reads/writes piece-by-piece (a stream) instead of all at once.
- **plug straight in** — connects without an adapter. *Here*: works with existing tools without format conversion.

### Q3 — What is UMAP?

**Simple version.** UMAP is a tool that takes high-dimensional vectors (like your 1024-dim Jina embeddings) and squishes them down to 2D or 3D so you can plot them on a screen. The point is to *see* your embedding space — clusters become visible, outliers become visible, drift becomes visible.

Picture 10,000 query embeddings, each a list of 1024 numbers. You can't draw 1024-D space — your monitor is flat. So you need a projection that maps the cloud of points to 2D such that points close in 1024-D are still close in 2D, and points that were far are still far. UMAP is the algorithm that does that projection while preserving as much original structure as possible.

**Acronym.** Uniform Manifold Approximation and Projection. The "manifold" word is the key — UMAP assumes high-dim data lives on a lower-dimensional curved surface (a manifold) embedded inside the high-dim space, like how a crumpled piece of paper still has 2D structure even though it occupies 3D space. UMAP's job is to *uncrumple* the paper.

**How it works (high level), two steps:**

1. **Build a graph in high-dim space.** For each point, find its k nearest neighbors (default k=15). Connect them with edges weighted by distance. This graph is UMAP's model of the manifold's local structure — "near here, things look like this."
2. **Lay out the same graph in 2D.** Place points in 2D so the graph's edges have similar weights to high-dim. Solve via gradient descent. Neighbors stay neighbors; non-neighbors stay apart.

The "uniform" part is a regularization assumption — UMAP assumes the data is roughly uniformly distributed on the manifold. When that assumption breaks, layouts can mislead.

**Why not PCA or t-SNE?**

- **PCA** — linear; fast and interpretable; loses curved structure. Two clusters that bend around each other in high-dim get smashed together.
- **t-SNE** — non-linear; preserves local structure beautifully; quadratic-time (slow on 100K+ points); distorts global distances; stochastic across runs.
- **UMAP** — non-linear like t-SNE; near-linear time; preserves global structure better; stable across runs. Released 2018, became the default for embedding viz within two years.

**Production usage in lesson 10.** This is exactly how Phoenix's embedding viewer works:

1. Pulls query embeddings from a recent time window (say, last 24h).
2. Pulls corpus chunk embeddings from a reference window.
3. Runs UMAP on the combined set, projects to 2D.
4. Plots corpus one color, queries another, OOD queries a third.

What you SEE: queries form a cloud near the corpus cloud most of the time. When drift starts — users asking about things you weren't designed for — the query cloud begins to *separate* from the corpus cloud on the plot. You can literally watch a new OOD cluster form off to the side over a week. **That's drift made visible.**

The classic Phoenix loop: engineer spots a drifting cluster, clicks it, sees the actual queries, realizes "users are asking about a feature we don't document yet". The drift detector says "something changed"; UMAP shows you WHAT changed.

**The honest caveats.**

1. **Inter-cluster distances are NOT meaningful.** Only "are these points in the same cluster" is. Cluster A being "twice as far" from B as from C is a layout artifact, not a real property. Don't read distance into the plot.
2. **Hyperparameters matter a lot.** `n_neighbors` controls local-vs-global tradeoff. Small → fine clusters; large → continental shape. Default 15. Always look at 5 / 15 / 50 before concluding.

**One-line summary.** UMAP is the lens that lets you literally *look at* your embedding space.

**Gloss**

- **squish / project down** — literally compress into a smaller space. *Here*: reduce a vector's dimensions while keeping shape.
- **manifold** — literally "many folds" (Latin). *Here*: a curved surface with fewer dimensions than the space it sits inside (like a 2D sheet crumpled in a 3D room).
- **uncrumple** — literally undo a crumpled paper. *Here*: flatten a curved manifold into its natural lower-D shape.
- **outlier** — literally lying outside the main group. *Here*: a point far from any cluster.
- **layout artifact** — *artifact* literally means man-made (museum artifact). *Here*: a feature of the output that comes from the algorithm, not the data — misleading.
- **continental-scale** — literally the size of a continent. *Here*: the broadest, largest-scale structure.
- **lens** — literally focusing glass. *Here*: a viewing tool that brings hidden structure into focus.

### Q4 — Explain the `with` block in Python (`with logger.start_span("retrieve") as s:`)

**Simple version.** `with` is Python's "open and guarantee close" pattern. Like opening an umbrella when it starts raining — you don't want to forget to close it when you go indoors. The `with` block tells Python "I'm using this thing; when I'm done, handle cleanup automatically, even if something goes wrong."

The classic example:

```python
with open("file.txt") as f:
    data = f.read()
# file is automatically closed here, even if an exception happened
```

Without `with`, you'd write the same thing as:

```python
f = open("file.txt")
try:
    data = f.read()
finally:
    f.close()
```

`with` is syntactic sugar for that try/finally idiom. The "open / use / guaranteed close" pattern was so common Python gave it a keyword.

**The protocol.** Any object supports `with` by implementing two methods:

- `__enter__(self)` — runs when entering the block. Returns whatever gets bound to `as`.
- `__exit__(self, exc_type, exc_value, traceback)` — runs when leaving the block (normal exit OR exception). Returns `True` to swallow the exception, else re-raise.

So `with logger.start_span("retrieve") as s:` desugars to:

```python
_cm = logger.start_span("retrieve")
s = _cm.__enter__()
try:
    # block body
    ...
finally:
    _cm.__exit__(exc_type, exc_value, traceback)
```

**Step-by-step for a span block:**

```python
with logger.start_span("retrieve") as s:
    s.set_attribute("query", q)
    docs = retrieve(q)
    s.set_attribute("doc_count", len(docs))
```

1. `logger.start_span("retrieve")` creates a Span with `name="retrieve"` and a `start_ts`.
2. `__enter__()` pushes the span onto the logger's open-spans stack (so children know their parent) and returns `self` — bound to `s`.
3. Block runs. Add attributes. Call functions. Any inner `start_span` becomes a CHILD whose `parent_id` is set from the stack.
4. Block exits (normally or by exception). `__exit__` stamps `end_ts`, computes `duration_ms`, pops the stack, writes one JSON line to `traces.jsonl`. Records any exception as a span event before re-raising.

No manual `start()` / `end()` calls. No try/finally to remember. The `with` keyword handles every code path.

**Where this pattern shows up:**

- **Files** — `with open(...)`
- **Locks** — `with lock:` — acquire / release
- **Transactions** — `with conn.begin():` — begin / commit-or-rollback
- **Temp dirs** — `with tempfile.TemporaryDirectory() as d:`
- **HTTP sessions** — `with requests.Session() as s:`
- **Spans / traces** — what we just walked through

The superpower is **exception safety** — even if code blows up mid-block, cleanup still runs. Locks released. Files closed. Spans emitted with a duration.

**Three wins for our `start_span` specifically:**

1. **Auto end-timestamp** — can't forget to call `end()`.
2. **Auto parent-tracking** — nested `with` blocks build the parent/child tree because `__enter__` pushes onto a stack and `__exit__` pops it.
3. **Exception capture** — `__exit__` receives the exception info; span records the failure as an event, then re-raises. Observability on the error path for free.

**The `as` is optional.** Use it when you need a handle on the object:

```python
with lock:                              # no `as` — just acquire/release
    do_critical_work()

with logger.start_span("retrieve") as s: # `as s` — you'll add attributes
    s.set_attribute("query", q)
```

**The shortcut: `contextlib.contextmanager`.** Turns a generator into a context manager — anything before `yield` is `__enter__`, anything after is `__exit__`:

```python
from contextlib import contextmanager

@contextmanager
def start_span(name):
    span = Span(name)
    span.start_ts = time.time()
    try:
        yield span               # __enter__
    finally:
        span.end_ts = time.time() # __exit__
        write_to_jsonl(span)
```

Same protocol, less boilerplate. Our `trace.py` uses the explicit `__enter__`/`__exit__` form because it needs the exception-info parameters; `@contextmanager` is the most common shortcut otherwise.

**TL;DR.** `with X as y:` calls `X.__enter__()`, binds the return to `y`, runs the block, then *guarantees* `X.__exit__()` runs — whether the block finished normally or threw. Python's exception-safe open/use/close pattern. Makes spans impossible to leak.

**Gloss**

- **syntactic sugar** — sweetness added to make something more pleasant. *Here*: shorter syntax that compiles to the same try/finally code, just more readable.
- **protocol** — literally a set of rules. *Here*: a contract — "implement `__enter__` and `__exit__` and your object works with `with`".
- **boilerplate** — repetitive setup code you'd otherwise write the same way every time.
- **leak** (a resource) — literally fluid escaping a container. *Here*: a resource opened and never closed, slowly accumulating until the program crashes.
- **stamp** (a timestamp) — literally pressing an ink stamp. *Here*: recording the current time as a field.
- **handle** — literally something you grip. *Here*: a variable referencing an object so you can call methods on it.
- **stack** — literally a pile. *Here*: a data structure you push onto and pop from in last-in-first-out order.
- **desugar** — opposite of *syntactic sugar*. *Here*: rewriting the convenient syntax into its longer, more explicit equivalent.

### Q5 — First real `main.py` run analysis (threshold=0.95, mock=False, N=100)

**The output:**

```
hit rate            9.00%
mean cached lat     813.7 ms
mean uncached lat   6332.8 ms
drift divergence    0.3051   (alerting from batch 2 onward)
alerts fired        9
est. cost (USD)     $0.0728
```

Three honest signals worth reading separately.

#### Signal 1 — hit rate 9% is below 25% target. Threshold is too tight for Jina v3 paraphrases.

Tour says Jina v3 clusters paraphrases at 0.85–0.95. Threshold is 0.95. So cache only catches the very tightest paraphrases — questions that are literally word re-orderings. The 30 near-dups scatter across the 0.85–0.95 band; we caught the 9 closest, the other 21 fell just below 0.95 and missed.

**Fix:** drop threshold to 0.90 and re-run. Hit rate jumps to ~25–30%. Drop to 0.85 and you'll see 50%+ but start getting false positives — different questions sharing enough vocab to crash through. The threshold-tuning curve is hit-rate UP vs false-positive UP. The number you ship is the one where hit rate is high AND the false-positive sample is acceptable.

#### Signal 2 — drift alert fires from batch 2 onward. The query-document asymmetry problem.

Divergence 0.26–0.31, all above the 0.25 alert threshold, even though batches 2–9 are mostly cooking queries (in-corpus). The OOD batch should be the OUTLIER, not the baseline. Why is everything alerting?

**Because queries and corpus chunks aren't the same thing in embedding space.** The reference centroid is built from CORPUS CHUNKS — recipe paragraphs, 100–500 tokens each, full of cooking nouns and steps. Incoming queries are SHORT QUESTIONS — 5–20 tokens, full of question words. They differ structurally even when they're about the same domain. The query cloud sits in a *different region* of embedding space from the chunk cloud — even when both are about lasagna.

This is the **query-document asymmetry problem**. It's WHY retrieval works (questions and answers cluster together but aren't on top of each other), and it's why naive drift detection on raw query embeddings vs chunk embeddings is broken in production.

**Three production fixes:**

1. **Reference window of past QUERIES, not corpus chunks.** Build reference from a snapshot of yesterday's queries. Compare today's centroid against that. Apples to apples.
2. **Reference from a representative SAMPLE of expected queries.** Use the golden_set or a hand-curated query bank as reference.
3. **HyDE-style symmetry** — embed each incoming query through a "hypothetical answer" prompt first before measuring drift. Both sides in answer-shape. Lesson 7 territory.

Easiest lesson-10 fix: change `drift.py` reference from corpus chunks to the cooking queries in `traffic_replay.json` (filter `kind=="novel"` so OOD doesn't pollute reference). Re-run — batches 2–9 sit below 0.25, OOD batch jumps above. Drift detection working correctly.

#### Signal 3 — latency is honest and the cache gives 7–8× on hits.

813ms cached vs 6.3s uncached. The 6.3s is real lesson-9 pipeline (hybrid + cross-encoder + LLM listwise + Groq gen). The 813ms cached is one Jina embedding call + Chroma lookup + zero generation. Cache benefit confirmed.

Cost $0.0728 for 100 queries → $0.73 per 1000 → ~$22/month at 30k queries/month. After retuning to 30% hit rate, drops to ~$15/month. Higher traffic with longer-tail caching pushes per-query cost down further.

#### Production lessons that hold beyond this lesson

- **Threshold defaults from blog posts are model-specific.** 0.95 was a Jina-v3 number. On OpenAI text-embedding-3-large the equivalent paraphrase threshold is more like 0.55. Always measure on your traffic.
- **Drift reference must match drift signal in shape.** Query-side reference for query-side signal. Chunk-side reference for chunk-side signal. Don't mix.
- **Cache hit rate is a tunable, not a metric.** Move the threshold knob until the (hit rate × 1 - false-positive rate) product is maximized.

**Gloss**

- **gotcha** — literally "got you" — slang for a hidden trap that catches you. *Here*: a non-obvious failure mode that surprises you the first time.
- **sweet spot** — literally the optimal contact point on a tennis racket. *Here*: the threshold value where hit rate is high without false positives getting bad.
- **outlier** — already glossed.
- **apples to apples** — idiomatic for a fair comparison between two like things. *Here*: drift comparison between two distributions of the same shape.
- **knob** — already glossed.
- **crash through** — idiomatic for breaking past a barrier. *Here*: a query crossing the threshold that shouldn't have, producing a false positive.
- **headline benefit** — the most prominent or noteworthy advantage. *Here*: the result you'd lead with when pitching the feature.

### Q6 — Is semantic caching just a vector search with n=1, then we re-query the corpus with the matched embedding?

Close, but ONE critical thing flips the whole picture.

The semantic cache stores `(query_embedding → ANSWER)`, not `(query_embedding → chunks)`. On a cache hit, you **return the cached answer directly and skip the entire pipeline**. No re-retrieval. No reranking. No LLM generation. THAT is where the 7–8× speedup comes from. If you re-ran retrieval and generation on every hit, you'd only save the embedding step (~100ms out of 6300ms) — not worth the complexity.

**The actual flow:**

```
INCOMING QUERY
     │
     ▼
embed query (Jina)
     │
     ▼
cache.lookup(emb, n=1)  ───────── score >= 0.95 ?
     │                                  │
     │  YES (HIT)                        NO (MISS)
     │    │                               │
     │    ▼                               ▼
     │  return cached answer            retrieve top-N from corpus
     │  ✂ pipeline cut                  cross-encoder rerank
     │                                   LLM listwise rerank
     │                                   generate with Groq
     │                                   cache.insert(query, emb, answer, chunk_ids)
     │                                   │
     ▼                                   ▼
  RETURN ANSWER ◀────────────────────────┘
```

**What's the same as retrieval, what's different:**

1. **Same:** Chroma vector search with cosine similarity. Same engine, different collection.
2. **n=1 vs n=k.** Cache uses 1 (only the closest past query matters). Retrieval uses 5–30 (you want a list of chunks for the LLM).
3. **Hit returns ANSWER, not chunks.** `cache.py:81-95` writes `answer` into Chroma metadata; `lookup` returns it from `meta.get("answer")`.
4. **Hit short-circuits the pipeline.** No subsequent retrieve/rerank/generate. That's the whole point.

**Why cache the answer, not the chunks?**

Two flavors exist in production:

| Variant         | Cached payload                | Saves on hit                    | Risk                  |
|-----------------|-------------------------------|---------------------------------|-----------------------|
| Answer cache    | `(query → answer, chunk_ids)` | retrieve + rerank + GENERATE    | staleness if corpus changes |
| Retrieval cache | `(query → chunk_ids)`         | retrieve + rerank only          | weaker savings        |

Most production systems use **answer cache with a TTL** (24h is common) — biggest cost savings, freshness guarded by expiry. The lesson 10 cache is the answer-cache flavor.

**The `chunk_ids` field in `insert` is for CITATION REUSE, not re-querying.** When a cached answer is returned, the chunk_ids ride along in metadata as breadcrumbs back to the source, so the user still sees "cited recipes 3 and 5". Not a re-query handle.

**Cache embedding is the QUERY embedding, not the answer embedding.** Never embed the answer. The match is pure query-to-query: "is this new question close enough to one we've answered before?"

**Mic drop:** if a cache hit means doing the work again, it isn't really a cache.

**Gloss**

- **short-circuit** — literally an electrical path that bypasses the intended route (and usually causes a fault). *Here*: jumping straight to the answer, skipping the rest of the pipeline.
- **breadcrumbs** — literally bits of bread left to retrace a path (Hansel and Gretel). *Here*: small references kept on a record so you can trace it back to its source.
- **stale** — literally bread or food gone old. *Here*: data that was once fresh but is now out of date.
- **TTL (time-to-live)** — literally "how long this thing survives". *Here*: an expiration window after which a cache entry is auto-evicted.
- **flavor** (of an algorithm) — literally a taste or variety. *Here*: a variant or version of a pattern.
- **payload** — literally the cargo a vehicle carries. *Here*: the actual data stored in a record alongside its key.
- **ride along** — idiomatic for traveling with something else. *Here*: extra fields attached to a record that travel with it but aren't the primary key.

### Q7 — Shadow testing: route old-pipeline traffic to a new candidate pipeline, users see only old, we observe new under the hood?

Yes — that's exactly the model. Three production mechanics make it work safely.

**1. The shadow request runs ASYNC, not blocking.** User waits only for the old pipeline. The candidate runs in a fire-and-forget background task — if it takes 6 seconds or crashes, the user never sees it. Shadow follows you around without slowing you down.

```python
def handle_request(query):
    answer = old_pipeline.run(query)            # blocking, user-facing
    background_tasks.add(shadow_run, query)     # async, invisible
    return answer

def shadow_run(query):
    candidate_answer = new_pipeline.run(query)
    trace_store.write({
        "query": query,
        "old_answer": ..., "new_answer": candidate_answer,
        "old_latency": ..., "new_latency": ...,
    })
```

**2. Candidate must be SIDE-EFFECT-FREE.** Footgun that burns teams: if the candidate writes to the DB, sends email, charges a card, posts to Slack — you can't shadow it, because "running it" already did the damage. Shadow works for **pure read-side pipelines** like RAG retrieve+generate. For pipelines with side effects, use canary releases or feature-flag-with-kill-switch instead.

**3. Real traffic is dramatically richer than your golden set.** This is the WHY of shadow testing. Your 30-query golden set is what YOU thought users would ask. Real traffic is what they ACTUALLY ask — typos, mixed-language, sarcasm, deeply specific edge cases. The long tail never makes it into hand-curated tests but is where regressions hide. Shadow exposes the candidate to the full distribution before any user is exposed.

**Cost.** During the shadow window you pay 2× compute. Most teams shadow on a SAMPLE — 10% of traffic — to keep costs down while still getting statistically useful comparison.

**Comparison ladder — each layer catches what the previous missed:**

```
golden set (CI gate)         →  catches obvious regressions, fast feedback, cheap, but FAKE distribution
        ↓
shadow test (real traffic)   →  catches edge cases + real distribution, no user impact, costs 2× compute
        ↓
A/B test (small % of users)  →  catches user-perception (CTR, satisfaction, escalations), real risk
        ↓
100% rollout
```

**The dividing lines:**
- Golden set is *cheap-and-fake*.
- Shadow is *cheap-and-safe-but-real*.
- A/B is *expensive-and-risky-but-truthful*.

Shadow is the rung between fake-and-fast and risky-and-true.

**Gloss**

- **shadow** — literally a dark shape that follows you. *Here*: a candidate pipeline that follows production traffic without affecting it.
- **fire-and-forget** — idiomatic for "send it off and don't wait for it" (cf. fire-and-forget missile). *Here*: kick off an async task without blocking on its result.
- **canary release** — historically miners brought canaries into coal mines as gas detectors. *Here*: deploy a new version to a tiny fraction of traffic FIRST so it dies before everything else does.
- **kill switch** — literally a button to shut something off in an emergency. *Here*: a feature flag that lets you instantly disable a new pipeline if it goes wrong.
- **the long tail** — literally the long thin part of a distribution curve, far from the peak. *Here*: rare query types that individually are uncommon but collectively make up a large fraction of traffic.
- **rung** — literally a step on a ladder. *Here*: one stage in a progression from cheap-and-low-confidence to expensive-and-high-confidence.
- **graduate to** — idiomatic for moving up to the next level. *Here*: progressing from one testing stage to the next.

## Comprehension Check (pre-challenge)

### CQ1 — Threshold ship decision

**Salman:** Start at 0.95 (tight, low false-positive). Watch in production. If no false positives, drop to 0.90. Don't touch again unless something changes.

**Sharpening:** good ratcheting procedure, but missing the DETECTION tool. "Watch for false positives" needs a mechanism — they don't announce themselves. Two production tools:

1. **Held-out "should-miss" set** — hand-curated pairs where second query should NOT hit first ("bake lasagna" / "bake cookies"). Run on every threshold change. Should-miss pair scoring above threshold = false positive caught in CI.
2. **Spot-check sample of live cache hits** — daily 20 random hits from trace store. Manually verify cached answer fits new query. 1+/20 wrong → ≥5% false positive rate → raise threshold.

Without these, false positives are invisible until a user complains.

Also missing: **re-tune when you swap embedding models** (the cosine score scale moves under your feet — see Q1 in this file).

### CQ2 — Drift reference choice ⚠️ first miss / second-pass GOT IT

**Salman first pass:** Warmup issue. Adjust warmup numbers; let it accumulate good avg values.

**Why first pass was wrong:** Not a warmup issue. The divergence values (0.27, 0.26, 0.27, 0.26…) don't trend DOWN as samples accumulate. They STABILIZE high. Warmup would mean divergence starts high and FALLS toward steady-state. It doesn't. It plateaus above 0.25 forever.

**Salman second pass:** "Corpus and queries don't embed the same in space. The corpus is just data; the query is a question — different. Why are we checking against corpus instead of actual questions? Cache compares query-to-query, drift should too."

**Got it on the rethink.** The fix is exactly what he proposed.

**Why the corpus-as-reference choice exists in `drift.py` at all:** cold-start convenience that doesn't actually work. On day zero you have a corpus but ZERO query history — there's been no traffic. The temptation is to use what you have (corpus chunks) as the reference baseline. The math runs. The result is nonsense because reference and signal are different shapes.

**Production patterns for getting query-side reference data:**

1. **Cold-start with a synthetic query bank.** Day zero: hand-curate or LLM-generate 50–200 representative expected queries. Embed them. That's your reference centroid. Drift = traffic centroid drifting away from "what we thought users would ask."
2. **Bootstrap from real traffic after warmup.** Run the system for 7 days with drift detection DISABLED. Collect every query. After 7 days, snapshot those queries, embed them, that's the reference. Now turn on drift detection. Drift = "today's traffic vs week-1 traffic."

Phoenix and LangSmith both do pattern 2 — they reference historical query distributions, never corpus distributions.

The lesson-10 `drift.py` corpus-reference is a teaching artifact (lets the mock-mode demo run without a separate query bank), not a production pattern.

**Subtler point — different drifts need different references:**

- **Domain drift** — users asking about new topics. Reference: in-domain queries. Detect: queries shifting toward unfamiliar embedding regions.
- **Behavioral drift** — same domain but different query SHAPES (longer, more typos, more conversational). Reference: yesterday's queries. Detect: shape shift.
- **Adversarial drift** — bots, scrapers, attack patterns. Reference: human-written examples. Detect: outlier concentration.

Production systems often run 2–3 drift detectors in parallel, each watching for a different kind of shift.

**Headline takeaway:** "Cache compares queries to queries, drift should too." Reference and signal in the same shape — apples to apples.

### CQ3 — Cache invalidation when corpus changes

**Salman:** Cache will invalidate via TTL. Not failure — letting old cache do its thing until new arrives. Or manually invalidate after shipping if can't wait.

**Sharpening:** TTL is right, but you're underweighting severity. For the TTL window (24h typical), users get the OLD WRONG temperature — 425°F instead of the corrected 375°F. That's not "letting old cache do its thing" — it's serving a *known-wrong answer* to real users for a full day. Recipe app: ruined food. Medical: dangerous advice. Legal: malpractice exposure.

**Production-correct answer: invalidate immediately on corpus change.** Three patterns:
1. **Manual flush on deploy** — CI runs `cache.clear()` after corpus update.
2. **Versioned cache keys** — include `corpus_version` in metadata; lookup only returns hits matching current version. Old entries dead on version bump.
3. **Chunk-id-tagged invalidation** — each cache entry stores `chunk_ids`. Chunk X updated → invalidate every entry citing X. Surgical.

The `chunk_ids` field in `cache.py:insert` enables pattern 3 — breadcrumbs aren't just for citations, they're also for surgical invalidation.

### CQ4 — Shadow vs A/B trigger (GPT-4 Turbo candidate, 1 week deadline)

**Salman:** Test both. Check GPT-4 Turbo cost, speed and accuracy will be good because the model is smarter, compare on real users.

**Sharpening:** right components, missing **sequencing** and the **"smarter ≠ better grounded"** insight.

**Sequencing — shadow FIRST, then A/B.** Not parallel. A/B exposes real users to a candidate that might be wrong. You only earn that risk after shadow has shown the candidate isn't worse on faithfulness/latency/cost. Parallel = take A/B risk before ruling it out = defeats the purpose of shadow.

**Smarter ≠ more faithful.** GPT-4 Turbo trained on different data with different RLHF may hallucinate differently than Llama 3.1 — sometimes producing more confident-sounding wrong answers because it's fluent. RAGAS faithfulness on shadow traffic is what reveals that. Pure-cost analysis won't catch it.

**One-week timeline:** 2 days shadow → 3 days A/B at 5% → 2 days A/B at 25% → ship. Tight but doable.

**Cross-lesson connection:** lesson 9's same-family-circularity rule applies here too — if your RAGAS judge is the same family as your candidate generator, you bias toward agreement. Run the shadow eval with a cross-family judge (gpt-oss-20b judging GPT-4 Turbo answers).

### Q8 — Shadow vs A/B: clarifying the dividing line

**Salman's confusion:** "Shadow means on our test golden data, A/B means on real users compared with old data, right?"

**Correction — three stages, one axis at a time:**

| Stage      | Traffic source     | Does the user see the candidate? | What you measure                                       |
|------------|--------------------|-----------------------------------|--------------------------------------------------------|
| Golden set | Curated test data  | No (no users involved)            | Faithfulness, latency on YOUR test queries             |
| Shadow     | Real user queries  | **No** (candidate invisible)      | Faithfulness, latency, cost on REAL queries            |
| A/B        | Real user queries  | **Yes** (5% see candidate)        | User-perception (CTR, satisfaction, complaints) + above|

**Cleanest mental model:**

- Golden set = **fake queries, no users.** Cheap and fast.
- Shadow = **real queries, no users see candidate.** Real distribution, zero user risk.
- A/B = **real queries, real users see candidate.** Real distribution AND real user impact.

Each stage uses more realistic signal at the cost of more risk. Shadow is the bridge — real-traffic truth without exposing anyone.

**Concrete failure-mode walk-through:** candidate pipeline says "bake lasagna at 850°F for 4 hours" (catastrophically wrong).
- Golden set catches it ONLY if your golden set happens to include a lasagna question.
- Shadow catches it within the 24h window — every real lasagna query in that window logs the wrong answer to trace store; daily diff flags it. **No user ever sees 850°F.**
- A/B catches it via complaints from the 5% bucket. Users WERE exposed; damage done.

That's why the order is **shadow → A/B**, never the reverse. Shadow proves the candidate isn't dangerous; A/B proves users actually like it. Two different questions, two different stages, in that order.

**Salman's second-pass takeaway:** "We should first shadow to check results, then if satisfied enable A/B for users." ✓

### Q9 — Walkthrough of `lesson-10/user-1/tests/test_main.py`

Three teaching ideas + 11 tests, each protecting one production property.

#### Idea 1 — The import block IS the spec

```python
from cache import CacheHit, SemanticCache
from ci_eval import GateResult, run_gate, write_synthetic_eval
from observe import TraceLogger
from pipeline import run
from traffic import ReplayMetrics, load_traffic, replay
```

Pytest *collects* tests by importing the file FIRST. If any name in this list doesn't exist as a stub, pytest dies with `ImportError` before running any test. **Open the test file first; every name in `from X import (...)` must exist.** This is the explicit lesson reinforcement for the recurring "test-imports-are-spec" struggle from lessons 1 + 2.

#### Idea 2 — Deterministic hash embeddings (testing trick)

```python
def _seeded_emb(text: str, dim: int = 64) -> list[float]:
    digest = hashlib.sha256(text.encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    v = rng.standard_normal(dim)
    v /= float(np.linalg.norm(v)) or 1.0
    return v.tolist()
```

How it works:
1. SHA-256 hash the text → 32 random-looking bytes.
2. First 8 bytes → seed for numpy RNG.
3. Generate a 64-dim normal-distribution vector.
4. L2-normalize so the vector sits on the unit sphere.

Result: every text deterministically maps to the same vector; different texts produce uncorrelated vectors. CI runs **without network calls** to Jina/OpenAI — fast and free.

`_near` adds tiny jitter to simulate paraphrase closeness:

```python
def _near(seed_text: str, jitter: float = 0.02, dim: int = 64) -> list[float]:
    base = np.asarray(_seeded_emb(seed_text, dim))
    rng = np.random.default_rng(0)
    nudge = rng.standard_normal(dim) * jitter
    v = base + nudge
    v /= float(np.linalg.norm(v)) or 1.0
    return v.tolist()
```

`_near("foo", jitter=0.02)` ≈ cosine 0.998 to `_seeded_emb("foo")`. Tight paraphrase pair, no real embedder needed.

**The catch:** `_seeded_emb("ERR_4021 PDF crash")` and `_seeded_emb("error 4021 PDF crash")` are TOTALLY different vectors because hash functions explode on tiny input differences. Real Jina would score them ~0.93; hash fakes score them ~0.0. So paraphrase tests must use `_near(parent_query)` — never two different strings. This was the scaffold bug fixed in `test_traffic_replay_metrics_shape`.

#### Idea 3 — Each test protects ONE production property

| Test | Production property |
|---|---|
| `test_cache_hit_above_threshold` | Genuinely-matching queries hit and return correct answer + citations |
| `test_cache_miss_below_threshold` | Unrelated queries don't false-positive |
| `test_cache_threshold_is_configurable` | The threshold knob actually works (protects against "I tuned but code ignored it") |
| `test_cache_stats_tracks_hits_and_misses` | Metrics are correct (protects against tainted-counter bugs that contaminate every downstream decision) |
| `test_observe_writes_jsonl_per_span` | Every span produces exactly one JSONL line — no duplicates, no missing |
| `test_observe_nests_child_spans` | Parent-stack works — gives Phoenix/LangSmith the flame chart hierarchy |
| `test_traffic_replay_metrics_shape` | Per-category tallying is correct (no double-counting OOD as near-dup) |
| `test_load_traffic_returns_200_with_distribution` | Test corpus stays well-formed when edited |
| `test_gate_blocks_below_floor` | CI gate actually blocks deploys below floor — otherwise it's theater |
| `test_gate_blocks_on_regression` | Catches slow-bleed regressions (1%/week × 10 weeks) that absolute floor would miss |
| `test_pipeline_run_is_callable` | Slim wrapper is wired up |

**Reading rule.** When you write tests later, the question is "what production property would break if this test was missing?" — not "did I get coverage?"

#### Three takeaways

1. **Tests-as-spec works only if you read the imports first.** The docstring literally tells you "Open this file FIRST."
2. **Hash-based test embeddings are a powerful pattern.** Fast, deterministic, network-free. Caveat: no semantic structure between unrelated strings.
3. **Each test = one production property.** Read tests as a list of properties to defend, not a coverage report.

**Gloss**

- **collect** (pytest) — literally gather things up. *Here*: pytest's discovery phase where it imports test files and finds test functions before running any of them.
- **stub** — literally a small fragment left after cutting (a tree stub, a check stub). *Here*: a function or class with the right signature but no real logic — usually raises `NotImplementedError`.
- **explode on tiny input differences** — idiomatic for "blow up disproportionately to small changes". *Here*: hash functions like SHA-256 are designed so a one-character change in input produces a totally different output (avalanche effect).
- **slow bleed** — already glossed; quality dropping a tiny amount each release until cumulative damage is huge.
- **gate is theater** — *theater* literally means a performance for show. *Here*: code that pretends to enforce a rule but doesn't actually block anything — it just LOOKS like it does.
- **tainted counter** — literally a contaminated measurement. *Here*: a metric that's wrong, so every decision based on it is also wrong.
- **avalanche effect** — literal: a small disturbance triggering a huge cascade of snow. *Here*: hash function property where a 1-bit input change produces ~50% output change.

## Quizzes

### LQ1 — Cache cold-start invariant

You ship the cache to a brand-new service with zero query history. On day-one traffic, what's the cache hit rate, why, and what's the operationally correct thing to monitor for the first 7 days?

> **Answer.** Hit rate is **0%** on day one (cache starts empty; every query is a miss-then-insert). The cache only becomes useful AFTER the first paraphrase of an already-cached query. The first 7 days you monitor `cache.entries` (growing) and `cache.hit_rate` (climbing from 0 toward steady-state). If hit rate doesn't start climbing by day 3–4, your traffic is too unique for caching to help — kill the project. If it climbs faster than expected, your traffic is more repetitive than thought; you can raise the threshold and still keep the same hit rate, buying yourself a smaller false-positive surface.

### LQ2 — JSONL trace span ordering

Spans are appended to JSONL as they EXIT, not as they enter. So in a nested run with `outer { inner { } }`, what's the line order in the file? Why does this matter for trace consumers?

> **Answer.** `inner` is written FIRST, `outer` SECOND. Reason: spans emit on `__exit__`, and `inner` exits before `outer` does. Trace consumers (Phoenix, LangSmith) cannot assume the parent appears before its children — they must build the tree by joining `parent_id → span_id` after reading the whole batch. This is why every span carries an explicit `parent_id` instead of relying on positional nesting.

### LQ3 — Threshold sweep ROI

You run the 200-query replay at thresholds 0.85, 0.90, 0.93, 0.95. Hit rates are 48%, 31%, 7.5%, 2%. Wrong-answer rates (manually spot-checked from 20 samples per threshold) are 3/20, 1/20, 0/20, 0/20. Which threshold do you ship and why?

> **Answer.** **0.90** — best operating point. 0.85's 15% wrong-answer rate is too high for a customer-facing app (target was <1%; even <5% would be the absolute ceiling). 0.93's 7.5% hit rate is too low to justify the cost of running the cache infrastructure. 0.95 is even worse on hit rate. 0.90 hits the conjunctive bar: hit rate ≥25% AND wrong-answer rate ≤5%. Production rule: the threshold you ship is the one where BOTH the hit-rate floor AND the false-positive ceiling are met — never just one.

### LQ4 — Drift reference asymmetry

Your monitoring dashboard shows query-embedding centroid divergence at 0.31 (well above the 0.25 alert threshold) for three weeks straight, even though product analytics shows no change in user behavior. Your reference is the corpus chunks. What's wrong, and what's the fix?

> **Answer.** Reference / signal shape mismatch (query-document asymmetry). Corpus chunks are long paragraphs (100–500 tokens); incoming queries are short questions (5–20 tokens). They live in different regions of embedding space even when about the same topic. The high divergence isn't drift — it's the structural mismatch baked into your reference choice. Fix: rebuild the reference centroid from a representative sample of EXPECTED QUERIES (golden_set, hand-curated) or from the first 7 days of real traffic logs. Reference and signal must be the same shape — apples to apples.

### LQ5 — Ladder of testing

Your team built a candidate pipeline that's 30% faster but uses a different model family. You have 1 week to ship. Sequence the testing: golden set → ? → ? → 100% rollout. What does each stage uniquely catch that the previous one misses?

> **Answer.** Golden set → **shadow test** → **A/B test** → 100% rollout. Golden set catches obvious regressions on YOUR test queries (cheap, fake distribution). Shadow catches edge cases on REAL traffic distribution without exposing users (the long tail that golden sets always miss). A/B catches user-perception metrics like clickthrough/satisfaction/escalation that shadow can't measure (requires actual user interaction). Each stage uses MORE realistic signal at the cost of MORE risk. Skipping shadow means you take A/B risk before ruling out the dangerous failure modes — the 850°F-lasagna bug type.

## Memorable lines

> "If a cache hit means doing the work again, it isn't really a cache."

> "Cache compares queries to queries. Drift should too. Reference and signal must be the same shape — apples to apples."

> "The threshold you ship is the highest one where you still serve the paraphrases you care about."

> "Telemetry must never break the caller."

> "Faithfulness floor + regression tolerance — neither alone is enough. Floor catches one-shot disasters; tolerance catches slow bleed."

> "Tests aren't coverage. Each test protects one production property. Read them as a list of properties to defend."

> "Shadow proves the candidate isn't dangerous. A/B proves users actually like it. Two different questions, two different stages, in that order."


