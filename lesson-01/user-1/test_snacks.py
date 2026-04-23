"""
Self-check tests for find-my-snack.

Run: python3 -m pytest test_snacks.py -v

These tests will fail with a clear ImportError or AttributeError until you've
implemented `find_top_snacks` in main.py. Once they pass, you've nailed the
challenge.
"""

import os
import pytest

from main import SNACKS, find_top_snacks


requires_api_key = pytest.mark.skipif(
    not os.environ.get("JINA_API_KEY"),
    reason="JINA_API_KEY is not set — export it to run the tests.",
)


@requires_api_key
def test_sweet_query_ranks_a_sweet_snack_in_top_3():
    results = find_top_snacks("something sweet and chocolatey", SNACKS, top_k=3)
    assert len(results) == 3, "Expected exactly 3 results"

    top_3_text = " ".join(snack for snack, _ in results).lower()
    sweet_markers = ["chocolate", "caramel", "honey", "mango", "matcha"]
    assert any(marker in top_3_text for marker in sweet_markers), (
        f"Expected a sweet snack in top 3, got: {[s for s, _ in results]}"
    )


@requires_api_key
def test_spicy_query_ranks_a_spicy_snack_in_top_3():
    results = find_top_snacks("something crunchy and spicy", SNACKS, top_k=3)
    assert len(results) == 3

    top_3_text = " ".join(snack for snack, _ in results).lower()
    spicy_markers = ["spicy", "chili", "flamin", "sichuan"]
    assert any(marker in top_3_text for marker in spicy_markers), (
        f"Expected a spicy snack in top 3, got: {[s for s, _ in results]}"
    )


@requires_api_key
def test_results_are_sorted_by_score_descending():
    results = find_top_snacks("creamy and comforting", SNACKS, top_k=5)
    scores = [score for _, score in results]
    assert scores == sorted(scores, reverse=True), (
        f"Expected scores sorted descending, got: {scores}"
    )
