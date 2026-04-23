"""
find-my-snack — lesson 1 challenge.

This file preserves your original solution (commented) alongside a clean version
that fixes the issues from REVIEW.md. Both are here so you can diff the two
mental models — what you wrote vs. the production-shaped equivalent.

Improvements in the clean version:
1. argparse moved INSIDE main() — top-level side effects broke `test_snacks.py`
   (argparse exited before pytest could import). Module top-level is for
   definitions; execution lives inside functions.
2. `find_top_snacks(query, snacks, top_k=3) -> list[tuple[str, float]]` —
   renamed from `rank()` and now returns (snack_text, score) tuples as the
   README + tests expect. Tests will now pass.
3. `dimensions=512` only (per README) — the double-embedding at 1024+512 was a
   nice exploration but not what the graded path asked for.
4. `plot_vecs` → `snack_vecs` (leftover naming from the agent-1 movie tour).
5. Indentation normalized to 4 spaces.
6. Vectorized similarity: `snack_vecs @ query_vec` replaces the per-item
   cosine_sim loop. Jina v3 returns pre-normalized vectors, so cosine sim
   collapses to a single matrix multiply. Fast and idiomatic for larger corpora.
"""

import os
import sys
import argparse
import numpy as np
import requests


SNACKS = [
    "Spicy Sichuan peanuts — roasted peanuts tossed in dried chili, numbing peppercorn, and a whisper of salt. Crunchy, fiery, addictive.",
    "Dark chocolate sea salt caramel bites — rich bittersweet chocolate wrapped around a soft, buttery caramel with flaky salt on top.",
    "Crispy kale chips — oven-baked kale leaves dusted with nutritional yeast and olive oil. Light, earthy, virtuous.",
    "Korean honey butter chips — thin potato crisps coated in sweet honey and savory butter powder. Crunchy, salty-sweet, weirdly nostalgic.",
    "Greek yogurt with wildflower honey and walnuts — creamy, tangy yogurt topped with floral honey and toasted walnut pieces.",
    "Flamin' Hot Cheetos — neon-red puffed corn snacks with an aggressive chili-lime seasoning. Crunchy, spicy, absolutely not subtle.",
    "Matcha white chocolate truffles — grassy, bittersweet matcha powder rolled into silky white chocolate ganache. Creamy, exotic, elegant.",
    "Buttery popcorn with parmesan and black pepper — freshly popped kernels tossed in melted butter, nutty parmesan, and cracked pepper. Savory, umami, cozy.",
    "Mango sticky rice — warm coconut-sweetened sticky rice with ripe, juicy mango slices. Sweet, creamy, tropical, comforting.",
    "Miso-glazed roasted almonds — whole almonds coated in a sticky-sweet miso glaze with a hint of ginger. Savory, umami, unexpectedly deep.",
]


# =============================================================================
# === Clean Version ===========================================================
# =============================================================================

def embed(texts, dimensions=512):
    response = requests.post(
        "https://api.jina.ai/v1/embeddings",
        headers={"Authorization": f"Bearer {os.environ['JINA_API_KEY']}"},
        json={
            "model": "jina-embeddings-v3",
            "input": texts,
            "dimensions": dimensions,
        },
        timeout=30,
    )
    response.raise_for_status()
    return np.array([item["embedding"] for item in response.json()["data"]])


def cosine_sim(a, b):
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


def find_top_snacks(query, snacks, top_k=3):
    vecs = embed([query] + snacks, dimensions=512)
    query_vec, snack_vecs = vecs[0], vecs[1:]

    # Jina v3 returns pre-normalized vectors → cosine sim == dot product.
    # One matrix-vector multiply does all N similarities in parallel.
    scores = snack_vecs @ query_vec

    order = np.argsort(scores)[::-1][:top_k]
    return [(snacks[i], float(scores[i])) for i in order]


def main():
    parser = argparse.ArgumentParser(description="Find-My-Snack")
    parser.add_argument("query", help="What are you craving?")
    parser.add_argument("--top", type=int, default=3, help="Number of results to show")
    parser.add_argument("--why", action="store_true", help="Show scores for ALL snacks")
    args = parser.parse_args()

    if not os.environ.get("JINA_API_KEY"):
        print("Set JINA_API_KEY to run this.")
        sys.exit(0)

    top_k = len(SNACKS) if args.why else args.top
    results = find_top_snacks(args.query, SNACKS, top_k=top_k)

    print(f'\nQuery: "{args.query}"')
    print(f"Showing top {top_k} of {len(SNACKS)} snacks\n")
    for place, (snack, score) in enumerate(results, start=1):
        print(f"{place}. [score: {score:.3f}] {snack}")


if __name__ == "__main__":
    main()


# =============================================================================
# === My Solution (original — preserved for reference) ========================
# =============================================================================
#
# import os
# import sys
# import numpy as np
# import requests
# import argparse
#
# parser = argparse.ArgumentParser(description="Find-My-Snack")
# parser.add_argument("query", help="What are you craving?")
# parser.add_argument("--top", type=int, default=3, help="Number of results to show")
# parser.add_argument("--why", action="store_true", help="Show scores for ALL snacks")
#
# args = parser.parse_args()
#
# QUERY = args.query
# TOP_PICKS = args.top
# WHY = args.why
#
#
# def embed(texts, dimensions):
#     response = requests.post(
#         "https://api.jina.ai/v1/embeddings",
#         headers={"Authorization": f"Bearer {os.environ['JINA_API_KEY']}"},
#         json={
#             "model": "jina-embeddings-v3",
#             "input": texts,
#             "dimensions": dimensions,
#         },
#         timeout=30,
#     )
#     response.raise_for_status()
#     return np.array([item["embedding"] for item in response.json()["data"]])
#
# def cosine_sim(a, b):
#     return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
#
#
# def rank(query_vec, plot_vecs):
#     scores = [cosine_sim(query_vec, v) for v in plot_vecs]
#     order = np.argsort(scores)[::-1]
#     return [(i, scores[i]) for i in order]
#
#
# def print_ranked(title, ranked, top=3):
#       print(f"\n=== {title} ===")
#       for place, (i, score) in enumerate(ranked[:top], start=1):
#           print(f"{place}. [score: {score:.3f}] {SNACKS[i]}")
#
# def main():
#     if not os.environ.get("JINA_API_KEY"):
#         print("Set JINA_API_KEY to run this.")
#         sys.exit(0)
#
#     print(f'Query: "{QUERY}"')
#
#     vecs_1024 = embed([QUERY] + SNACKS, dimensions=1024)
#     ranked_1024 = rank(vecs_1024[0], vecs_1024[1:])
#     print_ranked("Ranked with 1024 dims (full)", ranked_1024, len(SNACKS) if WHY else TOP_PICKS)
#
#     vecs_512 = embed([QUERY] + SNACKS, dimensions=512)
#     ranked_512 = rank(vecs_512[0], vecs_512[1:])
#     print_ranked("Ranked with 512 dims (Matryoshka truncated)", ranked_512, len(SNACKS) if WHY else TOP_PICKS)
#
#
# if __name__ == "__main__":
#     main()
