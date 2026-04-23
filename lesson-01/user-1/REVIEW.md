# Review: find-my-snack

**Verdict:** Passed with notes

## What you did well
- Clean `embed()` — batched `[query] + snacks` in one API call, `raise_for_status`, timeout, numpy matrix return. That's the right shape.
- Graceful `JINA_API_KEY` guard in `main()` with a helpful message and `sys.exit(0)`.
- Shipped two stretch goals on your first try: `--top` and `--why`.
- Kept the 1024-vs-512 comparison from the tour — good instinct for verifying Matryoshka claims instead of taking them on faith.
- `cosine_sim` is one clean line. No over-engineering.

## What to improve
- `parser.parse_args()` runs at module import time, which breaks `test_snacks.py` (SystemExit on import). Move argparse inside `main()`.
- The README asked for `find_top_snacks(query, snacks, top_k=3) -> list[tuple[str, float]]`. You have `rank()` returning `(index, score)` instead — different name, different return shape. The tests import `find_top_snacks` by name and will fail.
- README spec said `dimensions=512`; you're doing both 1024 and 512 (two API calls). Fine as an exploration, but the graded path should be one call at 512.
- `plot_vecs` is leftover naming from the agent-1 movie tour — rename to `snack_vecs`.
- `print_ranked` is indented with 6 spaces instead of 4. Consistent within itself, but mismatched with the rest of the file.

## Teaching moments

The biggest thing this submission reveals: you're comfortable with the mechanics (HTTP call, numpy, cosine math) but haven't yet internalized the **module-as-a-library** discipline. Running argparse or I/O at module scope is a Python anti-pattern — it means your file can only be used as a script, never imported by tests, REPLs, or downstream code. The fix is mechanical (wrap in `if __name__ == "__main__":` or move into `main()`), but the habit is worth forming early: **module top-level is for definitions; execution lives inside functions.** This will matter a lot more in week 3 when you're wiring agents together and one module's import-time side effect can silently break another.

Second thing worth reinforcing: the loop `[cosine_sim(q, v) for v in vecs]` is fine at N=10, but Jina returns **pre-normalized** vectors, which means cosine similarity collapses to a single matrix multiply: `scores = vecs @ query_vec`. When you hit 100K chunks in week 2's RAG lesson, that one change is the difference between 8ms and 8 seconds. Worth rewriting `rank()` once just to feel it.

## If you want to go further
- Rename `rank` → `find_top_snacks`, return `(snack_text, score)`, run `pytest test_snacks.py -v` with your key set, and watch it go green.
- Add the low-confidence fallback from stretch goals (`if top_score < 0.3: ...`) — one line, and a good reminder that embeddings don't "refuse" bad queries, they just return their least-bad guess.
- Try the vectorized form: `scores = vecs[1:] @ vecs[0]`. Benchmark it against the list-comp at N=10 and N=10_000.
