# Lesson 5 Challenge Review

## Verdict
PASS. All 18 tests green, all three functions correctly implement the spec, and the eval on the hard set empirically demonstrates both the win and the failure mode of hybrid retrieval.

## What worked
- Function signatures match the test import contract exactly — no struggle regression from lessons 1 and 2. You read the tests first.
- `import main` stays clean. No heavy work at module scope; the `_get_bm25_index()` and `_get_collection()` lazy singletons do their job, and `tests/ -v` collects without a Jina key.
- `reciprocal_rank_fusion` is textbook RRF: `enumerate(..., start=1)` for 1-indexed ranks, `defaultdict(float)` as the accumulator, `sorted(..., reverse=True)` at the end. No off-by-one, no score leakage from the input ranked lists.
- `search_bm25` correctly uses the dict-returning helper, tokenizes the query with the same `tokenize()` used to build the index (the symmetry matters — divergent tokenization is a common silent bug), and sorts before truncating.
- `search_hybrid` is the right kind of boring: strip scores, feed id-lists to RRF, slice to `top_k`. No pre-calibration of BM25 scores against dense similarity — which is the entire point of RRF.
- No lesson-4 leakage into your three functions or surrounding code. The scaffold was restructured cleanly.

## Teaching moment
The empirical result is the real lesson, not the code. Your eval shows:

- noodle-soup: FIXED (MRR 0.50 → 1.00) — BM25's exact match on "soup" dragged miso-ramen ahead of lasagna.
- raw-egg: FIXED (MRR 0.25 → 1.00) — another lexical rescue.
- serves-four: REGRESSED (dense recall 0.50 → hybrid recall 0.00) — hybrid returned zero correct chunks.

That serves-four regression is exactly the mechanism from the Q6 theory: when BOTH retrievers miss the gold chunk in their respective top-k, fusing them doesn't conjure it into existence — it just locks in the misses. Hybrid is not a free lunch. The aggregate numbers tell the story cleanly: BM25 alone (MRR 0.939) beat hybrid (MRR 0.909) on this eval because BM25 was already very strong on this corpus, and fusing a weaker dense channel into it pulled a few results down. The generalizable takeaway: **hybrid wins when the two retrievers fail on different queries; it loses when one retriever is dominant and the other is noise on the queries where it matters.** Always eval before shipping it.

## Minor nudges
- `float(score)` in `search_bm25` is defensive against numpy types — fine to keep, but note that `numpy.float64` passes `isinstance(x, float)` so the cast isn't strictly required. Knowing the choice is what matters.
- Consider over-fetching in `search_hybrid` — e.g. pull top 20 from each retriever, fuse, then trim to `top_k=5`. It gives RRF more material to reconcile and can mitigate the serves-four failure mode. Not in scope for the test contract, but a real-world knob.

## Empirical result
Three lesson-4 failures, three distinct fates under hybrid. The two lexical-signal queries (noodle-soup, raw-egg) flipped from broken to perfect — BM25 saw the rare tokens dense had blurred. The one query without a lexical lifeline (serves-four) got worse, because fusing two retrievers that both miss doesn't help you find what neither found. Aggregate MRR dropped slightly vs. BM25-alone (0.909 vs. 0.939). That's the honest picture of hybrid retrieval: it's a query-level tool, not a corpus-level magic wand.

## Ready for lesson 6?
Yes. You nailed the contract, the implementation is idiomatic, and — more importantly — you can now describe both WHERE hybrid helps and WHERE it hurts in concrete terms from your own eval. That's the level of understanding lesson 6 will build on.
