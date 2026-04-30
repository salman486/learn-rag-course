# Lesson 10 — Production RAG Operations

Welcome to lesson 10. Lesson 9 left you with a RAG pipeline that answers questions correctly. This lesson is about everything you need to ACTUALLY RUN that pipeline in production without burning your wallet, going blind to failures, or shipping silent quality regressions.

Picture lesson 9 as the engine. You proved the engine works. Lesson 10 is the dashboard, the warning lights, the seatbelt, and the inspection sticker that says "yes, this is safe to drive". Same car. Different concern.

There are five new ideas in this lesson, plus one bonus thread:

1. **Semantic caching** — store past answers; when a near-identical question arrives, serve from cache. Cuts cost and latency dramatically.
2. **Structured tracing** — every stage emits a timestamped breadcrumb in OpenInference format. Phoenix and LangSmith both consume this schema natively.
3. **Embedding drift detection** — watch the centroid of incoming queries vs the corpus; alert when the user-base starts asking about things you weren't designed for.
4. **CI regression gate** — re-run the golden set on every change; block deploys if quality drops below the floor or regresses too far from last pass.
5. **A/B / shadow testing strategy** — covered as theory in the tour. The win condition is conjunctive: faithfulness AND latency AND cost, never one alone.
6. (Bonus) **Anthropic prompt caching** — `cache_control: ephemeral` on system prompts gives a 90% discount on cached input tokens. We touch on the cost math.

The project layout sits in `lesson-10/agent-1/`. Each module is a thin layer wrapping the lesson 9 pipeline — `pipeline.py` imports it, `cache.py` sits in front of it, `trace.py` watches it, `drift.py` watches the queries flowing INTO it, and `ci_eval.py` re-tests it on every change. The CLI in `main.py` runs the whole stack against 100 synthetic queries.

We'll walk it module by module. By the end you'll have a mental model of what every piece of a production RAG operations layer does and why.

**Gloss**

- **shell** — literally the protective outer layer of a nut or egg. *Here*: a wrapper of operational code (caching, monitoring, gating) sitting around a core pipeline without modifying it.
- **gate** — literally a barrier you can open or close. *Here*: code that decides yes-or-no on a numeric threshold, blocking a deploy if the score is below the bar.
- **regression** — literally "going backwards". *Here*: when a new version of the pipeline scores WORSE than the last passing version on the same test set.
- **drift** — literally slowly being carried off course by a current. *Here*: gradual change in the distribution of incoming queries away from what the system was designed for.
- **shadow testing** — literally a shadow follows you but isn't you. *Here*: routing a copy of live traffic to a candidate pipeline without exposing its outputs to users; you compare quietly.


## 2. lesson-10/agent-1/main.py:64-137

This is the conductor. Picture an orchestra warming up: each musician (cache, trace, drift detector, pipeline) is a fully-formed soloist on their own, but you need someone with a baton to bring them in at the right moment and keep them in time. `main()` is that conductor.

Read the function top to bottom and you'll see the order of operations:

1. **Wipe the cache** (line 71-72) so the run is reproducible. In real production you'd never do this on every run; here it makes the demo's hit-rate numbers honest.
2. **Pick embed/run functions** (lines 76-82). The `--mock` flag swaps in deterministic hash-based fake embeddings and a no-op pipeline so you can show the orchestration WITHOUT spending a cent on Jina or Groq tokens. Without `--mock`, it pulls in lesson-09's real pipeline via the slim `pipeline.py` wrapper.
3. **Build the drift baseline** (line 84). Reference embeddings come from the corpus chunks themselves — "what the system was designed to know about". The drift detector compares live queries against this baseline.
4. **Wire the trace logger and instrument** (lines 90-91). `instrument_pipeline` is the magic glue — it returns a NEW callable that, when invoked, automatically emits spans for retrieve, rerank, generate, cache.lookup, cache.hit, cache.miss. The original `run_fn` is unchanged.
5. **Replay** (line 109). The driver feeds each query through the wrapped pipeline, batches by 10, and at the end of every batch checks the drift detector and prints a one-line snapshot.
6. **Print the metrics table** (lines 116-133). Total queries, hits, misses, hit rate, latency split by cache outcome, drift state, alerts fired, estimated cost, per-kind breakdown.

Notice what's NOT in main: the actual pipeline logic, the cosine math, the Chroma plumbing. Each of those lives in its own module so you can test them in isolation. Main is just the score; the modules are the instruments.

The simple → technical → production layering: simple is "run a hundred queries through". Technical is "wrap the pipeline with a cache, a tracer, and a drift watcher". Production is "every batch, ask is anything broken or different from yesterday, and shout if so".

**Gloss**

- **conductor / orchestra** — analogy for one piece of code coordinating several independent components.
- **mock** — literally a fake stand-in (a mock-up of a building, mock-up of a UI). *Here*: a function that pretends to be the real one but returns fixed/deterministic values, used so tests and demos don't depend on network or paid APIs.
- **wired up** — literally connecting electrical components. *Here*: passing references between modules so they can talk to each other (cache → trace → drift).
- **baseline** — literally the lowest line on a chart, the starting reference. *Here*: a snapshot of "normal" against which we measure deviation.
- **batch** — literally a group of items processed together (batch of cookies). *Here*: a fixed-size group of queries handled before we pause to check metrics.


## 3. lesson-10/agent-1/cache.py:35-49

Imagine you run a help desk. Every day, the same handful of questions show up worded slightly differently: "where's the printer?", "printer location?", "I need to print, where?". Smart help desks have a sticky note next to the operator: "if it's roughly this question, here's the answer". That's a semantic cache.

Three things happen in `__init__`:

**1. Persistent storage on disk (line 41).** We use `chromadb.PersistentClient` so the cache survives restarts. In production you'd point this at shared storage (Redis with vector ext, Pinecone, an actual managed Chroma) — but for a demo, a local directory is exactly the right shape. Same API, smaller blast radius.

**2. Cosine-space collection (line 43).** Setting `hnsw:space: cosine` tells Chroma to score similarity using cosine distance. Cosine is the right metric for sentence embeddings because length doesn't matter — only direction. "How long do I bake the lasagna" and "lasagna oven time" should embed in roughly the same direction even though one is much longer.

**3. Threshold knob (line 38).** This is the entire game of semantic caching. Set it too low (0.85) and you risk the cache returning a paraphrase of a DIFFERENT question that happens to share words. Set it too high (0.99) and the cache almost never hits and you're paying full freight on every query. The sweet spot depends on your embedding model and your query distribution. Step 5 has the hands-on demo.

Hit and miss counters live on the instance (lines 46-47). They reset every time you create a new SemanticCache, which means you should treat each replay run as a fresh observation window — not aggregate across days.

Production layer: real shops add a TTL field, partition keys (different cache namespace per tenant), and a write-through guard that re-validates against a fresher pipeline run every N hits to catch staleness. We're keeping it simple here.

**Gloss**

- **cache** — literally a hidden store of supplies (squirrel's cache of nuts). *Here*: a fast lookup of recently-computed answers so we skip the slow re-computation.
- **hit** — literally landing on a target. *Here*: the cache had a stored answer matching the query closely enough; we serve it.
- **miss** — opposite of hit. *Here*: nothing close enough in cache; we fall through to the real pipeline.
- **threshold** — literally the strip of wood at the bottom of a doorway you step over. *Here*: a numeric bar; scores above it count as a hit, below as a miss.
- **knob** — literally a turnable dial on a stove or radio. *Here*: a parameter you tune by experimentation, not first principles.
- **blast radius** — literally the area of damage from an explosion. *Here*: the scope of impact when something breaks; "small blast radius" = local mistake hurts only this one thing.


## 4. lesson-10/agent-1/cache.py:50-79

Picture the librarian-with-a-memory analogy from the intro. A guest walks up. The librarian has to decide: "have I answered something close to this before?" Three things have to be true to say yes:

**There's anything in the cache at all** (line 52-54). Empty cache = certain miss. Counter increments, return None.

**Chroma found a closest neighbor** (line 56-60). We ask for the top 1 by similarity. Chroma returns it as a distance (lower is closer in cosine-space — distance and similarity are inverses). We convert with `score = 1.0 - distance` to get back to the intuitive "1.0 means identical, 0.0 means orthogonal, negative means opposite" cosine similarity.

**The score is above the threshold** (line 61-63). This is THE check. If yes, it's a hit and we return the cached answer along with the score and the original chunk_ids (so downstream code can still cite sources). If no, we accept that we don't have a confident match and let the request fall through to the real pipeline.

Notice line 66-71: we serialize `chunk_ids` as JSON because Chroma's metadata fields can only store scalars. This is a tiny but critical production detail — if you stored a list directly, Chroma would silently drop or stringify it weirdly. Always serialize lists/dicts going into vector store metadata.

The hit-rate is the metric you care about during ops. Once cache + threshold are in place, you watch hit-rate over the first week. If it's lower than expected, your threshold is too strict OR your traffic isn't repeating as much as you thought. If it's higher than expected, double-check the false-positive rate on a sample — high hit-rate could mean the cache is returning wrong answers for sufficiently-different questions.

Layered explanation: simple is "look it up; if close enough, return". Technical is "cosine top-1 in Chroma, convert distance to similarity, threshold-gate". Production is "watch hit-rate AND false-positive sample manually for the first month, then tune".

**Gloss**

- **fall through** — literally passing through a hole. *Here*: a request that doesn't get caught by an early check (cache lookup) continues to the next layer (real pipeline).
- **scalar** — literally a single number, not a vector or list. *Here*: storage backends often only accept simple types (string, int, float, bool); lists must be serialized.
- **orthogonal** — literally at 90 degrees to. *Here*: two embeddings unrelated to each other have cosine similarity around 0.
- **false positive** — a false alarm; saying yes when the truth is no. *Here*: cache returning a hit for a query that should NOT have matched the stored entry.
- **fall-through** — see "fall through" above; same idea, used as a noun.


## 5. lesson-10/agent-1/cache.py:127-176

This `if __name__ == "__main__"` block exists for ONE reason: to make threshold tuning visible. Run `python cache.py` and you'll see real numbers from real Jina embeddings.

Here's what actually happens when I ran this on my machine:

```
Seed: 'how long do I bake the lasagna'
  paraphrase 'lasagna oven time' -> cosine 0.903
  decoy      'how long do I bake the cookies' -> cosine 0.614

-- threshold 0.85 (loose) --
  paraphrase hit? True
  decoy hit?      False

-- threshold 0.95 (strict) --
  paraphrase hit? False
  decoy hit?      False
```

Read those numbers. The paraphrase ("lasagna oven time") scored **0.903** against the seed query — high enough to clearly mean the same thing. The decoy ("how long do I bake the cookies") scored **0.614** — same shape of question, totally different recipe, and the embedding model knew the difference.

So at threshold **0.85**, the paraphrase hits and the decoy correctly misses. At threshold **0.95**, the paraphrase ALSO misses — too strict. The sweet spot for this query family with Jina v3 is somewhere between 0.85 and 0.92, and you find it by replaying real traffic and watching where false positives start appearing.

This is why threshold tuning is the ENTIRE game of semantic caching. The same code with threshold 0.85 vs 0.95 has wildly different production behavior:

- 0.85 = high hit rate, occasional wrong-answer leak (high recall, low precision)
- 0.95 = low hit rate, never serves a wrong cached answer (high precision, low recall)

Production rule: start at 0.95, watch your hit rate for a week, then drop the threshold a notch at a time until you hit the false-positive cliff. Once you see one wrong-answer leak, back the threshold up and stop tuning.

Different embedding models cluster paraphrases at different cosine ranges — Jina v3 groups paraphrases around 0.85-0.95, OpenAI's `text-embedding-3-large` groups them around 0.45-0.55, BGE-base around 0.85-0.95. The threshold is model-specific. Always re-tune when you swap embedding models.

**Gloss**

- **decoy** — literally a fake bird hunters use to attract real ones. *Here*: a deliberately-similar-but-different test query used to probe whether the cache mistakenly returns a hit.
- **sweet spot** — literally the part of a baseball bat where contact feels best. *Here*: the parameter range where the system performs noticeably well; usually a narrow band you have to find empirically.
- **recall** — literally remembering. *Here*: the fraction of true matches your system actually catches; high recall = catches most of them.
- **precision** — literally exactness. *Here*: the fraction of your system's "yes" answers that are actually correct; high precision = when it says yes, it's right.
- **leak** — literally fluid escaping a container. *Here*: a wrong cached answer making it back to the user; one leak is one user-visible bug.
- **cliff** — literally a sudden drop in terrain. *Here*: a parameter point where behavior changes abruptly (false-positive rate jumping from near-zero to several percent).


## 6. lesson-10/agent-1/trace.py:1-13

Why bother with structured traces? Because the alternative is `print("got here")` scattered through your pipeline, and three months from now when something is slow in production you'll be SQL-grepping logs trying to figure out which stage costs you the 4-second tail latency.

Structured tracing solves this by making every stage emit a small, machine-readable record. You get a flame chart for free. Spans nest, so you can see "the pipeline took 4.2s — of which retrieve was 200ms, rerank was 600ms, generate was 3.4s". Now you know where to optimize.

We write JSONL because:

- One line per span is easy to tail (`tail -f traces.jsonl | jq`).
- No schema lock-in — each line is a self-contained record.
- Trivial to ship to S3, BigQuery, ClickHouse later if you outgrow grep.

The attribute names match the **OpenInference** spec. OpenInference is the open standard for LLM-app traces — fields like `input.value`, `output.value`, `retrieval.documents`, `llm.token_count.total`, `embedding.dim`. Why does this matter?

**Two production-grade trace tools both consume OpenInference natively:**

- **Phoenix** (Arize, Apache 2.0, free, self-hostable). Local-first; you run it as a Docker container or `pip install`, point your traces at it, get an interactive flame-chart UI plus UMAP visualizations of your embedding space. Excellent for the "is my retrieval pulling weird chunks?" diagnostic moment.
- **LangSmith** (LangChain Inc, freemium SaaS). LangChain-native; works without code changes if you're using LangChain primitives. Nested traces, prompt diffing, eval runs in one UI. Better if you're already in the LangChain ecosystem and willing to send traces to a hosted platform.

You don't need either one to use these traces — they work fine as JSONL. But the moment you DO want a visual UI, you don't have to rewrite anything: the schema is already correct.

Production rule: always emit traces in a standard schema, even if you're not using a UI yet. Future-you will thank present-you.

**Gloss**

- **span** — literally the distance from one end to the other (a span of bridge, a span of time). *Here*: one timed unit of work in a trace; has a start, an end, a name, and attributes.
- **flame chart** — visualization where each function/span is a horizontal bar; nested calls stack vertically. Looks like a flame; reveals where time goes.
- **JSONL** — JSON Lines. One JSON object per line, separated by newlines. Append-friendly; one record corruption doesn't break the file.
- **trace** — literally the path or mark left behind. *Here*: the full timeline of one request, made up of many spans.
- **OpenInference** — the open-standard schema for LLM-app traces. Vendor-neutral, like OpenTelemetry but specialized for prompts/contexts/responses.
- **freemium** — a hybrid of free + premium pricing; basic tier free, advanced features paid.


## 7. lesson-10/agent-1/trace.py:24-99

Two classes do all the work: `Span` and `TraceLogger`.

**`Span` is a context manager** (lines 37-48). The pattern is:

```python
with logger.start_span("retrieve") as s:
    s.set_attribute("input.value", query)
    chunks = do_retrieval(query)
    s.set_attribute("retrieval.documents", chunks)
```

When you enter the `with` block we record `start_ts`. When you exit, we record `end_ts`, compute duration, and append a JSON line to the log file. If the block raised, we also record `error` in attributes — bugs leave a trail.

**Spans nest naturally via a stack** (lines 38-39, 76-79). Every Span pushes its `span_id` onto `logger._stack` on enter and pops on exit. When you call `start_span` without an explicit parent_id, we look at the top of the stack and use that. The result: deeply-nested spans (pipeline → retrieve → embed_query → http_request) automatically get the correct parent_id chain. You don't have to thread span objects through your code.

**`TraceLogger._write` is what makes a span real** (lines 81-94). It serializes one record per span with all the OpenInference fields:

```json
{
  "trace_id": "tr_a1b2c3",
  "span_id": "sp_x9y8",
  "parent_id": "sp_x9y0",
  "name": "cache.lookup",
  "start_ts": 1735689600.123,
  "end_ts": 1735689600.135,
  "duration_ms": 12,
  "attributes": {"cache.threshold": 0.95, "cache.hit": true, "cache.score": 0.97},
  "events": [{"name": "cache.hit", "ts": ..., "attributes": {"score": 0.97}}]
}
```

Each pipeline run gets a fresh `trace_id` (line 70-74). So if you tail the log during a 100-query replay, you see 100 distinct trace_ids, each with its own tree of spans. Phoenix or LangSmith would render each trace as its own flame chart.

Production hardening (not in this lesson) would add: async writes (don't block the pipeline on I/O), batch flushes, sampling (don't trace 100% of traffic at scale), and a graceful close on SIGTERM. The structure here is correct; the buffer-and-flush layer is what you bolt on.

**Gloss**

- **context manager** — Python pattern using `with`. Runs setup on entry, cleanup on exit, even if the block raises.
- **stack** — literally a pile where you push on top and pop from the top. *Here*: tracks which span is currently active so children know their parent.
- **flame chart** — see step 6 — horizontal-bars-nested-vertically diagram of timing.
- **trail** — literally a path left behind. *Here*: the recorded breadcrumbs of an error so you can reconstruct what happened.
- **bolt on** — literally attaching with a bolt. *Here*: adding a feature on top of an existing structure without rewriting it.
- **flush** — literally pushing fluid through. *Here*: writing buffered data to disk; "batched flushes" = don't write every line, write a chunk at a time.


## 8. lesson-10/agent-1/drift.py:27-45

Now we go from "what happened" (traces) to "what does normal look like" (drift). The reference centroid is the answer to the second question.

**The intuition.** Imagine all your corpus chunks as dots in a high-dimensional space. They cluster — recipes-about-baking sit in one neighborhood, recipes-about-broth sit in another, but all five recipes share enough vocabulary that they live in roughly the same general region. Take the average of all those dots and you get one point: the **centroid**. It's the geometric "middle of what the system knows about".

That centroid is your reference. It represents "the kind of question this system was DESIGNED to answer" because the corpus is what it was designed against.

In `__init__`:

- Line 38: `self.reference_centroid = reference_embeddings.mean(axis=0)` — straight average across all corpus chunks. One vector, same dim as the chunks.
- Line 39: `self.reference_variance` — how spread-out the corpus is. Stored for context; not used in the simple alert logic, but useful if you later want to scale the threshold by corpus diversity.
- Line 40-42: thresholds. `threshold` = how far the rolling-window centroid can drift before we alert. `window_size` = how many recent queries we average. `warmup` = minimum samples before we even consider alerting (line 78-79).

**Why warmup matters.** The first query through the system is always far from the corpus centroid because it's just one random point — averaging one point gives you that one point back, and a random query embedding will look "drifted" almost by definition. We need ~20 samples before the rolling average is stable enough to trust.

This is a deliberate "single bad query doesn't trip the alarm" design. Drift is a slow signal. If you want fast signals, you bolt on a different detector — content-classifier flags, embedding outlier detection, etc. — but those answer different questions.

**Production layer.** Real drift detectors track per-feature percentile shifts (KS test, PSI), not just centroid distance. Centroid-distance is the cheapest 80%-correct version, perfect for a starting point. Tools like Evidently, NannyML, or Aporia ship more sophisticated detectors out-of-the-box.

**Gloss**

- **centroid** — literally the geometric center of a shape. *Here*: the mean position of a set of vectors; for embeddings, "the average direction these vectors point".
- **dimension** — literally how many independent measurements; *here*: each coordinate of an embedding (Jina v3 = 1024 dims).
- **variance** — literally how varied; *here*: a single number measuring how spread out a set of values is around their mean.
- **warmup** — literally the period before exercise where you stretch. *Here*: the initial period where we ignore alerts because we don't have enough data yet.
- **bolt on** — see earlier; attach without rewriting.
- **out-of-the-box** — literally working immediately after unboxing. *Here*: a feature you get for free without configuration.


## 9. lesson-10/agent-1/drift.py:46-91

Three methods turn a centroid into a live alarm: `observe`, `divergence`, `should_alert`.

**`observe(query_embedding)`** (lines 46-56). Every incoming query gets appended to a rolling window. We use `collections.deque(maxlen=window_size)` — when the window is full, the oldest element is auto-evicted. This means the detector always reflects the LAST 50 queries, not the all-time history. Fresh window every minute or so in normal traffic.

**`divergence()`** (lines 63-75). Take the mean of whatever's currently in the window. Compute cosine distance to the reference centroid. Output is in `[0, ~2]` where:

- `0.0` = window centroid points in identical direction to corpus → users are asking about the same stuff the system was designed for.
- `0.25` = noticeable drift → users have shifted topics. Maybe seasonal (post-Thanksgiving, everyone's asking about turkey instead of pasta).
- `1.0` = orthogonal → users are asking about completely unrelated things.
- `>1.0` = pointing roughly opposite → cosine similarity went negative, very rare in practice.

**`should_alert()`** (lines 77-81). Returns True only if BOTH:

1. Window has at least `warmup` samples (avoids early-startup false alarms).
2. Divergence exceeds `threshold` (avoids small-traffic noise).

Both conditions matter. Without the warmup guard, the first query always trips the alarm because a 1-element rolling average is just that element, which has nothing to do with the corpus centroid.

**What the alert MEANS in production.** A drift alert is NOT "auto-rollback the model". It's "a human should look at this batch". Read the recent queries, ask: are we suddenly serving a different user segment? Did we ship a feature that exposed the bot to new contexts? Is someone scraping us with off-topic questions? The alert is a tripwire, not a firefighter.

**A concrete example.** Say you ship a cooking RAG bot. Day 1-30, queries cluster around recipes — divergence stays under 0.1. Day 31, a marketing campaign drops a generic "ask anything" CTA on your homepage. Suddenly users are asking about your refund policy, your team, the weather. Divergence jumps to 0.4. The alert fires. You pull the recent queries, see the topical shift, and decide: route those queries to a different bot, or expand the corpus, or update the homepage CTA. The drift detector doesn't fix anything — it tells you to LOOK.

**Gloss**

- **rolling window** — literally a window that slides along (a rolling tape recording). *Here*: the most-recent N items, with old items dropped as new ones arrive.
- **divergence** — literally moving apart (two roads diverging). *Here*: a single number measuring how different two distributions are.
- **eviction** — literally being kicked out of a property. *Here*: an old item being dropped from the window when a new one arrives.
- **tripwire** — literally a wire stretched across a path that triggers an alarm when crossed. *Here*: an automated signal that something is worth looking at; not an automated fix.
- **firefighter** — opposite of tripwire — the thing that goes in and ACTS. *Here*: a process that auto-remediates; drift detectors are NOT this.
- **CTA** — call to action; the button or prompt asking the user to do something.


## 10. lesson-10/agent-1/ci_eval.py:96-172

The gate is the bouncer at the deploy door. Two checks must pass before the deploy gets in:

**Check 1: absolute floor** (line 135). `aggregate >= faithfulness_floor`. Even if you're better than yesterday, if your aggregate is below the bar (0.85 by default), you don't ship. Floor exists because "better than the last bad version" is still bad. Without the floor, a slow-bleeding pipeline can get worse by 1% every month for a year and never trigger anything — at the end of the year you've lost 12% and shipped every regression.

**Check 2: regression tolerance** (line 136). `aggregate >= last_pass.aggregate - regression_tolerance`. Even if you're above the floor, if you dropped more than 2 points (default tolerance) compared to the last passing run, you don't ship. Tolerance exists because a sudden 3-point drop is almost always a real regression even if the absolute number still looks okay.

**Why both, not one.** This is a load-bearing teaching point.

- Floor-only: vulnerable to slow-bleed. You stay barely-above-the-bar release after release; nothing trips because each individual drop is small. Eventually you go below the floor and SOMETHING is broken — but you don't know which release broke it.
- Tolerance-only: vulnerable to permanent damage. If you ship a regression that drops you from 0.92 to 0.78 once, then every future release just compares against 0.78 and never triggers — you've baked a regression into the baseline.

Both together: floor catches absolute disasters; tolerance catches sudden slides. Either alone is a footgun.

**The metric.** Lines 58-72 implement `claim_overlap` — fraction of the answer's content tokens that also appear in the retrieved contexts. Cheap. Self-contained. NOT what production uses. Production uses RAGAS faithfulness from lesson 9 (LLM-as-judge), which costs Groq tokens and is more accurate. We use the heuristic here so the gate logic is the teaching point and the demo doesn't burn API credits. The substitution principle: the metric is a knob; the gate logic is the frame.

**The trend file** (lines 158-160). `evals/{date}.json` written every run. Each file contains aggregate, per-query scores, last-pass-comparison, and reason. Two days from now you can plot aggregate over time and see if you're on a slow-bleed trajectory.

In CI, the GitHub Actions snippet looks like:

```yaml
- name: RAG regression gate
  run: |
    python lesson-10/agent-1/ci_eval.py
  # ci_eval.py exits 1 on fail — Actions blocks the merge automatically.
```

**Gloss**

- **bouncer** — literally a club doorman who decides who gets in. *Here*: code that decides whether a deploy is allowed to proceed.
- **floor** — literally the lowest level of a building. *Here*: an absolute minimum below which nothing is acceptable.
- **slow bleed** — literally a wound that loses blood gradually. *Here*: quality dropping by a tiny amount per release; invisible release-by-release, devastating over months.
- **footgun** — literally a gun pointed at your foot. *Here*: a feature that looks like it works but reliably hurts you in subtle ways.
- **load-bearing** — literally a wall that supports the building's weight. *Here*: an idea or piece of code that other things depend on; you can't remove it without collapse.
- **trajectory** — literally the path of a thrown object. *Here*: the path of a metric over time.


## 11. lesson-10/agent-1/ci_eval.py:76-95

Each gate run drops a JSON file in `evals/{YYYY-MM-DD}.json`. After a few weeks you have a directory full of timestamped scores, and that directory unlocks two things you can't get any other way.

**A/B comparison without re-running history.** When you want to know "did my contextual_llm_rerank config beat baseline?", you compare yesterday's baseline file (`evals/2025-04-28.json` with `passed: true, aggregate: 0.91`) against today's contextual run (`evals/2025-04-29.json`). Same golden set, same metric, different config. The trend file IS the A/B record. No need to re-run last week's pipeline; the score from that day is frozen on disk.

**Decay diagnostics.** Plot aggregate-over-time and the slope tells you something the daily check can't:

- Flat at 0.91 for 30 days = stable system, ship freely.
- Trending down 0.91 → 0.87 over 30 days = the corpus is going stale, OR the underlying embedding model deprecated, OR Groq nerfed the LLM weights silently. SOMETHING outside your code changed; investigate before the floor catches you.
- Spike-then-recover (0.91 → 0.78 → 0.91) = transient outage, probably a Jina rate-limit retry that returned partial responses. Logs will confirm. No action needed except documenting the spike.

**`_previous_pass`** (line 76-89) is what makes this a gate, not just a score-archive. It walks the directory in reverse-chronological order and finds the most recent file with `passed: true`. That's the comparison point — not yesterday's file (which might have failed), but the last KNOWN-GOOD baseline. This matters because if you've been failing for three days, "compare against yesterday" lets you slow-bleed; "compare against last pass" ratchets you back to known-good.

The implementation is simple: `sorted(evals_dir.glob("*.json"), reverse=True)` and read each one until you find `passed: true`. Robust to malformed files (try/except around the json.loads).

**Production layer.** A real shop would push trend files to durable storage (S3 with versioning) so they survive a CI runner being recycled, and pipe them into a dashboard (Grafana, Lightdash, or just a Streamlit page checked into the repo). The data is small — kilobytes per run — so durability is cheap.

**Gloss**

- **trend file** — literally a record of trend over time. *Here*: per-run snapshots stored in chronological order, used to compute change.
- **decay** — literally rotting; getting worse over time. *Here*: gradual quality drop in a model or pipeline as the world changes around it.
- **diagnostics** — literally medical examination findings. *Here*: signals you read to understand what's wrong.
- **nerf** — literally to make a foam toy version (Nerf gun). *Here*: secretly degrade a paid model's quality (gaming term turned ML term: "they nerfed the model").
- **stale** — literally bread that's lost freshness. *Here*: corpus or index that hasn't been updated to reflect new content.
- **ratchets back** — literally a one-way mechanism that locks each step. *Here*: comparison resets to the last good point, preventing a backward slide.


## 12. lesson-10/agent-1/data/traffic_replay.json:1-105

The traffic file is a 100-query stream split 30/60/10 across three buckets. Each bucket teaches a different concept by the way the system reacts to it.

**30 near-duplicates** (lines 32-61, ids `d001`-`d030`). Each one is a paraphrase of one of the first 30 novel queries (note `parent_id` field linking back). For example: `n001` is "how long do I bake the lasagna covered with foil?" and `d001` is "lasagna baking time covered". Same intent, different words. These are the queries your cache SHOULD hit — that's why we deliberately put each near-dup AFTER its parent. The parent goes through the full pipeline first, gets stored. The near-dup arrives later, embeds nearby, hits the cache. If your cache is working, hit-rate on this bucket should be 30%+.

**60 novel cooking queries** (lines 2-31 + 63-92, ids `n001`-`n060`). All in-domain (all five lesson-9 recipes), all genuinely different questions. These force the cache to miss, force the pipeline to run, and stress-test the embedding-space drift detector by EXPECTING low divergence — these queries are what the corpus was designed for, so divergence should stay small.

**10 OOD (out-of-domain)** (lines 93-103, ids `o001`-`o010`). "How do I fix my car battery", "who won the 2025 NBA finals", "what is the capital of Mongolia". Unmistakably not cooking. These should:
- Miss the cache (unrelated to anything stored).
- NOT match any chunks well (the pipeline should abstain or return a low-confidence answer).
- Push the rolling-window centroid further from the corpus centroid, which over enough OOD volume tips the drift detector.

**Why this exact split.** It mirrors steady-state production traffic in a stable product:

- 30% repeat questions (same thing reworded by different users) → caching is the win
- 60% in-domain new questions (the long tail of the topic) → pipeline does its job
- 10% OOD garbage (testers, bots, wrong-channel users) → drift detector earns its keep

Real production traffic will have different proportions, but the SHAPE is universal: there's always a near-dup tail you can cache, an in-domain main body you have to actually serve, and an OOD trickle that signals when something changed.

The OOD section at the END of the stream is also deliberate. Drift detection only fires once you've accumulated warmup samples, so OOD queries spread thin throughout 100 queries wouldn't move the centroid far enough. Concentrating them at the end gives the detector a clean signal to find — if it doesn't fire on a 10-OOD-in-a-row burst at the end, it's broken.

**Gloss**

- **bucket** — literally a container for grouping things. *Here*: a category of test data with shared properties.
- **near-duplicate / near-dup** — almost-the-same; literally a near-twin. *Here*: a paraphrase that means the same thing but uses different words.
- **OOD** — out-of-distribution. Statistics term: data that doesn't follow the same pattern as the training/reference set. *Here*: queries about topics the corpus has nothing to say about.
- **steady state** — engineering term for "the system has settled and is no longer changing rapidly". *Here*: traffic pattern after launch hype dies down.
- **long tail** — statistical shape: many low-frequency things. *Here*: the wide variety of in-domain questions, each rare on its own but collectively dominant.
- **stress-test** — literally testing under heavy load. *Here*: a deliberate test designed to push a component near its failure modes.


## 13. lesson-10/agent-1/traffic.py:70-120

The replay function is the engine of the demo. It takes the traffic stream, the wrapped pipeline (cache + traces + drift), and runs the full ops loop end-to-end while collecting metrics.

Read line 80 first: `out = pipeline_run_fn(entry["query"])`. Notice we don't call lesson-9's pipeline directly. We call `pipeline_run_fn`, which is the result of `instrument_pipeline(...)` from `trace.py` — the wrapped version that already knows how to consult the cache, write spans, and feed the drift detector. From the replay's perspective, it's just a function that takes a query string and returns a dict. All the operational machinery is hidden behind that function signature. This is the value of wrapping at the edge: the orchestration loop stays clean and reads like a flow diagram.

Lines 82-93 split metrics by cache outcome:

- `cache_hit=True` → record latency in the cached bucket (will be ~ms because no LLM call), add cached cost (zero — cosine-search is local).
- `cache_hit=False` → record latency in the uncached bucket (will be seconds because pipeline ran), add uncached cost.

This split is what makes the cost / latency story visible at the end. If hit rate is 0%, mean cached latency is 0 (no data) and mean uncached latency is 5+ seconds — the system is doing all the work. If hit rate is 30%, mean cached latency is sub-millisecond and you can compute "how much of the day's compute did we save by caching?".

Lines 96-106 are the drift checkpoint. Every 10 queries (one batch), we ask the drift detector: "what's the current divergence, are you alerting?". The snapshot is appended to alerts only if it's actively alerting; the `on_batch` callback is invoked for ALL batches so `main.py` can print every batch's divergence to the terminal — that's how the user sees drift building up in real time.

Why batch the drift check instead of checking after every query? Two reasons. First, it spreads alert frequency to roughly every-30-seconds in real production rather than every-second, which matches the human attention timescale. Second, computing the rolling-window centroid is O(window_size) — at 50-sample window and 100 queries you're doing 5000 ops if you check every query, vs 500 ops batched. Tiny in absolute terms here; not tiny at million-query-per-day scale.

`ReplayMetrics.as_dict` (lines 45-56) is what `main.py` uses to print the final table. Every metric is rounded for readability. The snapshot can be dumped to JSON if you wanted to feed it into your own dashboard.

**Gloss**

- **replay** — literally playing again (replaying a video). *Here*: feeding a recorded or synthetic stream of queries through the system to simulate production.
- **wrapped** — literally covered with a wrapper. *Here*: a function that has been augmented with additional behavior without changing its interface.
- **edge** — literally the boundary of an area. *Here*: the entry point of a system; "wrap at the edge" = add cross-cutting concerns at the entry function so internals stay clean.
- **callback** — a function passed in to be called at a specific moment. Like leaving your phone number with someone: "call me back when X happens".
- **checkpoint** — literally a stop along a route to verify status. *Here*: a periodic point in the loop where we measure something.
- **cross-cutting** — literally cutting across multiple things. *Here*: a concern (like logging or caching) that touches many parts of a system.


## 14. lesson-10/agent-1/main.py:95-137

Run `python main.py --limit 5` and you'll see something like this:

```
=== lesson 10 — production ops replay ===
threshold=0.95  drift_threshold=0.25  mock=False  N=5
trace log -> /Users/.../traces.jsonl

=== metrics ===
  total queries       5
  cache hits          0
  cache misses        5
  hit rate            0.00%
  mean cached lat     0.0 ms
  mean uncached lat   5471.7 ms
  drift divergence    0.4137
  drift alerting now  False
  alerts fired        0
  est. cost (USD)     $0.0040
  per-kind counts     {'novel': 5}
  cache entries       5
```

Read it row by row.

**Hit rate 0%, 5 misses.** Correct. The first 5 stream entries are all novel, so the cache has nothing to match. After 30 queries (when the near-dups arrive starting at d001), the hit rate climbs.

**Mean uncached latency 5.5s.** This is the lesson-9 baseline pipeline end-to-end: hybrid retrieve + cross-encoder rerank + Groq generate. In production this is the latency budget you're trying to ATTACK with caching.

**Mean cached latency would be ~ms** if any cache hits had occurred — cosine top-1 in a small Chroma collection is sub-millisecond, plus a tiny embedding API call. The whole point of caching: 5500ms → 50ms is a 100x speedup on the cached fraction.

**Drift divergence 0.4137, alerting=False.** The detector is computing divergence honestly (we're asking out-of-corpus questions plus the corpus reference doesn't perfectly match generic English query embeddings — natural mismatch). But warmup is 20 samples and we only fed 5, so it correctly refuses to alert. With `--limit 100`, you'd see divergence stabilize and alerts fire on the OOD batch at the end.

**Alerts fired = 0.** Same story. With 100 queries the OOD bucket triggers it.

**Cost estimate $0.0040.** Five uncached requests at our rough 0.0008 USD/uncached-call estimate. Replace this constant with your actual Groq invoice math — the field is there to make the cost story visible, not to be precise.

**Per-kind counts.** Mirror of the traffic file's bucket distribution restricted to the limit. With `--limit 100` you'll see `{'novel': 60, 'near_dup': 30, 'ood': 10}`.

**Cache entries = 5.** Five queries in, five new entries stored. Confirms the insert path is working.

If you flip to `--mock`, latency drops to milliseconds (no API), cost drops to zero, and the drift signal goes haywire because deterministic-hash embeddings don't have semantic structure. That's expected: `--mock` is for orchestration verification, not for realistic numbers. Always do at least one `--limit 5` run with real keys to see the actual latency profile of your stack.

**Gloss**

- **end-to-end** — literally from one end to the other. *Here*: covering the full path from request to final response.
- **latency budget** — literally money set aside for an expense. *Here*: the maximum time a request is allowed to take before it's "too slow"; you "spend" milliseconds across stages.
- **mismatch** — literally things that don't fit together. *Here*: two distributions that aren't aligned even though they should be related.
- **haywire** — literally tangled wire from a hay-baling machine. *Here*: behaving erratically; producing nonsense values.
- **invoice math** — literally calculating what's on a bill. *Here*: actual production cost numbers from your provider's billing page, vs estimates.


## 15. lesson-10/agent-1/requirements.txt:1-10

We anchor this step on requirements.txt because the topic is platform-agnostic — A/B testing strategy and Anthropic prompt-caching cost math don't live in any one file. They're decisions you make ABOVE the code.

## A/B / shadow testing — the win condition framework

When you're shipping a new pipeline version (say, swapping baseline for `contextual_llm_rerank`), the only valid win condition is **conjunctive**:

```
SHIP if  (faithfulness >= floor)
   AND   (latency_p95 <= budget)
   AND   (cost_per_query <= ceiling)
```

Never any single metric alone. Three failure patterns this prevents:

1. **The faithfulness mirage.** Candidate scores 0.94 vs baseline's 0.91. Looks great. But it's also 4x slower and 6x more expensive. If users see "thinking..." for 12 seconds vs 3, the better answer doesn't matter — they bounce. Latency budget catches this.
2. **The latency win.** Candidate is 2x faster but faithfulness dropped from 0.91 to 0.84. You're shipping more wrong answers, faster. Faithfulness floor catches this.
3. **The cheap-and-fast trap.** Candidate uses a smaller model — cheaper, faster, BUT hallucinates more. Both faithfulness and cost win, latency wins, but quality lost. Floor + sanity check on hallucination rate catches this.

**Shadow testing** is how you measure all three at once on real traffic. Route a copy of every request to the candidate pipeline (without surfacing its answers to users), log both pipelines' results to your trace store, then diff faithfulness/latency/cost over a 24-48 hour window. No user is exposed to a possibly-bad candidate; you learn the truth before you ship.

A/B testing is the next step: actually route X% of traffic to candidate, measure user-side outcomes (engagement, abandonment, follow-up rate). Shadow tells you "is the candidate behaviorally equivalent or better"; A/B tells you "do users actually prefer it".

## Anthropic prompt caching — the cost math

Production rule: anytime you have a prompt with a stable prefix (system prompt + few-shot examples + maybe the corpus context), use `cache_control: {type: "ephemeral"}`. The pricing model:

- **Cache write** = 1.25x normal input cost
- **Cache read** = 0.10x normal input cost (a 90% discount)
- **Default TTL** = 5 minutes from last hit
- **1-hour TTL** option = 2x write cost (pay double once, get 1 hour of reads at 10%)

Sample SDK pattern (you don't run this in lesson 10 but the shape matters):

```python
client.messages.create(
    model="claude-opus-4-7",
    system=[
        {
            "type": "text",
            "text": LARGE_STABLE_SYSTEM_PROMPT,
            "cache_control": {"type": "ephemeral"},
        }
    ],
    messages=[{"role": "user", "content": query}],
)
```

The break-even is roughly: if you read the cached prefix ≥ 2 times in 5 minutes, you've already saved money. At 10 reads, you've saved 87%. At a query rate above one per minute on a stable system prompt, prompt caching is essentially free wins. Combined with the semantic cache from this lesson, you're paying full freight on a small fraction of total requests.

The two caches operate at different levels:

- **Semantic cache** (this lesson) — skip the WHOLE pipeline when the query repeats.
- **Prompt cache** (Anthropic SDK) — skip re-tokenizing the system prompt on cache miss.

They stack. Use both.

**Gloss**

- **conjunctive** — literally "joined with AND". *Here*: a condition where every clause must be true (vs disjunctive = OR).
- **mirage** — literally an illusion in the desert. *Here*: a metric improvement that looks real but doesn't survive contact with the other dimensions.
- **shadow traffic** — literally a duplicate following along behind. *Here*: a copy of production requests sent to a candidate system without surfacing its results to users.
- **TTL** — time-to-live; how long a cache entry stays valid before it expires.
- **break-even** — literally the point where revenue equals cost. *Here*: the usage threshold above which the caching investment pays off.
- **ship** (verb) — literally to send a product out. *Here*: to deploy a new version to production users.
- **floor / ceiling** — used as metaphor for "minimum acceptable" and "maximum acceptable" respectively.


## 16. lesson-10/agent-1/README.md:1-94

## Summary & Key Takeaways

You've now seen every concept of production RAG operations stitched into one running project. Let's land them.

### The five concepts

1. **Semantic cache** — Chroma collection of past `(query, answer)` pairs, keyed by embedding similarity. The threshold is the entire game; tune by replaying real traffic and watching false positives. Default starting point: 0.95, tighten or loosen based on data.

2. **Structured tracing** — every stage emits a span; we write JSONL in OpenInference schema. Phoenix or LangSmith ingest this directly with no translation. Trace before you optimize — you cannot fix a slow pipeline if you don't know which stage is slow.

3. **Embedding drift detection** — rolling-window centroid vs corpus centroid; alert when divergence crosses a threshold AND warmup is past. The signal is distribution shift over time, not single bad queries. Treat the alert as "investigate", not "auto-rollback".

4. **CI regression gate** — golden re-run on every change, with both an absolute floor AND a regression tolerance vs last pass. Either alone is a footgun: floor-only allows slow bleed; tolerance-only bakes regressions into the baseline. Both checks together.

5. **A/B / shadow testing** — the win condition is `(faithfulness AND latency AND cost)`, never one metric alone. Shadow first to measure without exposing users; A/B second to measure user-side outcomes.

### Bonus — Anthropic prompt caching

90% discount on cached input tokens with `cache_control: ephemeral`. 5-minute default TTL, 1-hour option at 2x write. Stacks with semantic caching: prompt cache saves on the system prompt prefix; semantic cache saves on the entire pipeline.

### Three production rules to remember

1. **Cache thresholds tune to your traffic, not your gut.** No abstract reasoning will land you on the right number. Replay real traffic, watch false positives, raise the threshold until the leaks stop. Then leave it alone.

2. **Two gate checks, not one.** Faithfulness floor + regression tolerance. Either alone is exploitable. Both together create a ratchet that prevents slow bleed AND catches sudden drops.

3. **Win conditions are conjunctive.** When evaluating a new pipeline version: faithfulness ≥ floor AND latency ≤ budget AND cost ≤ ceiling. A win on one metric paid for by a loss on another is not a win — it's a swap. Measure all three before shipping.

### What you've built

A complete production-RAG operations shell that:

- Caches near-duplicate queries with cosine threshold matching (`cache.py`)
- Emits OpenInference-compatible JSONL traces for every stage (`trace.py`)
- Detects embedding-space drift over a rolling window (`drift.py`)
- Runs a CI regression gate with floor + tolerance + trend file (`ci_eval.py`)
- Replays a 100-query synthetic stream that exercises all of the above (`traffic.py`, `main.py`)
- Has 13 smoke tests, all passing without network (`tests/`)

You can take this layout and drop it on top of any RAG pipeline you build going forward. The lesson 9 `pipeline.py` was the engine; this is the operating system.

### Where to go from here

- Wire `ci_eval.py` into a real GitHub Actions workflow on a side project.
- Install Phoenix locally (`pip install arize-phoenix`) and pipe `traces.jsonl` into it for visual flame charts.
- Replace `claim_overlap` with the RAGAS faithfulness metric from lesson 9 — same gate logic, real metric.
- Build a small Streamlit dashboard reading `evals/*.json` to plot aggregate over time.
- Add a per-tenant namespace to the SemanticCache (`collection_name = f"q_cache_{tenant_id}"`) and run multi-tenant evals.

That's it. You now know what the dashboard, the warning lights, the seatbelt, and the inspection sticker look like — and you have a working version of all of them.

**Gloss**

- **operating system** — literally the layer between hardware and applications. *Here*: extended metaphor — your RAG pipeline is the engine; this lesson is the OS layer that keeps it running safely in production.
- **slow bleed** — already glossed; gradual quality drop invisible release-by-release.
- **ratchet** — literally a one-way mechanism that prevents backward motion. *Here*: a check that pins the baseline to the last known-good value, preventing regressions from becoming the new normal.
- **swap** — literally trading one thing for another. *Here*: improving on metric A while getting worse on metric B; net-zero or negative.
- **multi-tenant** — literally multiple renters in one building. *Here*: software serving multiple customers from one deployment, with isolation between them.
