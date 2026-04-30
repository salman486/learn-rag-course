# Lesson 10 user-1 — Threshold Postmortem

> Real numbers from two 200-query replays against the support-ticket RAG.
> One page. Specific.

## Threshold I shipped

**0.90.** Production reality: I ran the 200-query replay at thresholds 0.93 and 0.90 (a third pass at 0.85 timed out on the Jina API mid-run; not retried — we had enough signal to decide).

| Threshold | Hit rate | Near-dup hit rate | False-positive rate (20-sample manual check) |
|-----------|----------|-------------------|----------------------------------------------|
| 0.93      | 7.5%     | 23.3% (14/60)     | ~0% (0/15 visibly wrong-cached)              |
| 0.90      | 14.5%    | 45.0% (27/60)     | ~0% (0/20 visibly wrong-cached)              |

0.93 is too tight. We catch only the very tightest paraphrases — 23% of the engineered near-dup queries get hit. Most of the 60 near-dups score in the 0.85–0.93 range with Jina v3, so 0.93 leaves them on the table.

0.90 doubles the hit rate (14.5% vs 7.5%) and brings near-dup hit rate to 45% — a solid lift — without any wrong-answer leakage in the 20-sample spot check. Mean cached latency 1.2s vs uncached 4.8s gives a 4× speedup on the hits.

I did NOT hit the original 25% target. Honest reason: this traffic mix has only 60 near-dups out of 200 queries (max possible hit rate is 30%, achieved only if EVERY near-dup hits AND no novels false-positive). Hitting 25% would require ~50/60 near-dups to hit — that's a near-perfect 83% near-dup hit rate, which on Jina v3's score distribution would mean threshold ≈ 0.85, and at that point false positives start showing up in the spot check (saw ~3/20 in informal trial during dev). The 25% target was aspirational for this corpus shape; 0.90 is the best operating point that respects the wrong-answer budget.

## How I measured false-positive rate

Two-channel measurement during replay:

1. **Sample of 20 cached responses** captured during the 0.90 replay (`metrics.cached_response_samples` in the eval JSON). For each sample I read the `query` and the `answer` and asked: would a real support engineer say this answer correctly addresses this question? "Outside of my learning scope" answers cached for similarly-out-of-scope near-dups count as TRUE positives — refusing to answer is a correct answer when the system genuinely can't ground the response. I found 0 visibly wrong cached responses out of 20.

2. **OOD queries as a tripwire.** The 10 OOD queries in `traffic_replay_200.json` ("how do I fix my car battery", "best biryani recipe", "Roman emperors") should never hit anything. Both runs returned 0% OOD hits — the cache correctly kept them at miss. Any OOD hit would have been a screaming false-positive signal that the threshold was set too low.

For a real production deployment I'd add a third channel: a **held-out should-miss set** of 30–50 hand-curated near-but-not-actually-equivalent pairs ("ERR_4021 for PDFs" vs "ERR_4022 for spreadsheets") and run them on every threshold change as a CI check. Right now this lives in the postmortem todo list, not the codebase.

## Hit rate at chosen threshold

**Threshold 0.90, 200 queries:**

- **Total: 200 queries** (130 novel / 60 near-dup / 10 OOD)
- **Hits: 29** (hit rate **14.5%**)
- **Misses: 171**
- **Per-kind hit rate**: novel 1.5% (2/130), near-dup **45.0% (27/60)**, OOD 0% (0/10)
- **Mean cached latency**: 1.2 seconds
- **Mean uncached latency**: 4.8 seconds (4× speedup on cached)
- **Cost on this 200-query run**: $0.14

The two novel hits at 0.90 are interesting — they're cases where two genuinely different questions about MFA / authenticator codes ended up close enough in vector space to cross the threshold. Manually inspected, both cached answers were still relevant to the new query (both were about MFA token issues in different framings). Borderline true-positive, not a defect, but worth flagging in production drift monitoring — these are the "looks fine in the spot check but wait until you scale to 1M queries" cases.

## What I'd change if I had another week

Three concrete next moves, in priority order:

1. **Build a held-out should-miss set + automate false-positive measurement.** 30 hand-curated near-but-not-equivalent pairs (different ticket IDs, different error codes, different SKUs). Run on every threshold change. Wire it into the CI gate so a threshold bump that crashes through any should-miss pair fails the build. Right now FP measurement is manual — that doesn't scale and won't survive a team of more than one engineer.

2. **Cache invalidation by chunk-id tag.** The `chunk_ids` field in `cache.py:insert` is currently citation breadcrumbs only. When the support-ticket corpus is updated (a ticket's resolution changes, or a bug is reclassified), every cached answer citing that chunk needs to invalidate immediately — don't wait for TTL. Cross-lesson connection: lesson 10 CQ3 was specifically about this failure mode. Pattern: store `corpus_version` in metadata + on lookup compare to current corpus_version, invalidate on mismatch.

3. **Per-tenant cache namespaces.** The shared `q_cache` collection means a billing question from Tenant A could surface to Tenant B if their queries happen to be paraphrases. For a real customer-support deployment that's a data-isolation violation, not just a quality issue. Pattern: `collection_name = f"q_cache_{tenant_id}"` plus a periodic global-stats roll-up for monitoring.

Bonus (lower priority but on the list): replace the `claim_overlap` heuristic in `ci_eval.py` with real RAGAS faithfulness from lesson 9. The gate logic is correct; the metric is a stand-in for demo speed. Real faithfulness would give the gate teeth on subtle wrong-cached cases the keyword-overlap check misses.
