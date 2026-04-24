"""Spec-contract tests for the cooking-assistant RAG.

The import block below IS the contract: every name listed there must exist
as a module-level function in main.py with the signature described in the
corresponding docstring.

If an import in this file fails, you are missing a required function.
If a test fails with NotImplementedError, that specific function still
needs to be written.

Tests 7 and 8 hit the network; they skip automatically unless the
relevant API keys are set.
"""

import os
import sys
import tempfile
from pathlib import Path

import pytest

# Make the sibling `main.py` importable regardless of cwd.
_HERE = Path(__file__).resolve().parent
_PROJECT_ROOT = _HERE.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from main import (
    load_recipes,
    chunk_recursive,
    embed_passages,
    embed_query,
    get_or_create_collection,
    ingest,
    retrieve,
    build_prompt,
    generate,
    answer,
    render,
)


RECIPES_DIR = str(_PROJECT_ROOT / "data" / "recipes")


# ------------------------------------------------------------------
# 1. Corpus loading
# ------------------------------------------------------------------

def test_load_recipes_returns_list_of_dicts():
    recipes = load_recipes(RECIPES_DIR)

    assert isinstance(recipes, list)
    assert len(recipes) == 5, f"expected 5 recipe files, got {len(recipes)}"

    for r in recipes:
        assert isinstance(r, dict)
        assert set(r.keys()) >= {"recipe_id", "source", "text"}, (
            f"missing required keys on recipe, got: {list(r.keys())}"
        )
        assert isinstance(r["recipe_id"], str) and r["recipe_id"]
        assert isinstance(r["source"], str) and r["source"].endswith(".md")
        assert isinstance(r["text"], str) and len(r["text"]) > 100

    recipe_ids = {r["recipe_id"] for r in recipes}
    assert recipe_ids == {
        "lasagna",
        "chocolate-chip-cookies",
        "chicken-tikka-masala",
        "caesar-salad",
        "miso-ramen",
    }


# ------------------------------------------------------------------
# 2 + 3. Chunking
# ------------------------------------------------------------------

def test_chunk_recursive_basic():
    # 2000-char string with paragraph + sentence structure so recursive
    # chunking has something to split on.
    paragraph = (
        "This is a sentence. This is another one. " * 10
        + "\n\n"
        + "Second paragraph starts here. It also has multiple sentences. " * 10
        + "\n\n"
        + "Third paragraph with some filler text for good measure. " * 10
    )
    # Pad if needed so we're comfortably over 2000 chars.
    while len(paragraph) < 2000:
        paragraph += " Extra filler sentence to reach length."

    chunks = chunk_recursive(paragraph, chunk_size=500, overlap=80)

    assert isinstance(chunks, list)
    assert len(chunks) > 1, "a 2000-char string should produce multiple chunks"
    for c in chunks:
        assert isinstance(c, str)
        assert c.strip() != "", "no chunk should be empty"
        # Allow some slack — overlap glues on up to `overlap` chars.
        assert len(c) <= 500 + 80 + 10


def test_chunk_recursive_preserves_content():
    original = (
        "Paragraph one. " * 30
        + "\n\n"
        + "Paragraph two. " * 30
        + "\n\n"
        + "Paragraph three. " * 30
    )

    chunks = chunk_recursive(original, chunk_size=400, overlap=60)
    joined_len = sum(len(c) for c in chunks)

    # With overlap, joined_len will be >= original; we just want a floor
    # proving we didn't silently drop most of the content.
    assert joined_len >= 0.9 * len(original), (
        f"joined chunks length ({joined_len}) is less than 90% of original "
        f"({len(original)}) — content is being dropped."
    )


# ------------------------------------------------------------------
# 4. Prompt construction
# ------------------------------------------------------------------

def test_build_prompt_structure():
    fake_retrieved = [
        {
            "text": "Bake the lasagna at 375F for 45 minutes total.",
            "source": "lasagna.md",
            "recipe_id": "lasagna",
            "chunk_index": 2,
            "distance": 0.25,
            "similarity": 0.75,
        },
        {
            "text": "Let the lasagna rest for 15 minutes before slicing.",
            "source": "lasagna.md",
            "recipe_id": "lasagna",
            "chunk_index": 3,
            "distance": 0.30,
            "similarity": 0.70,
        },
        {
            "text": "Chill the cookie dough for 30 minutes.",
            "source": "chocolate-chip-cookies.md",
            "recipe_id": "chocolate-chip-cookies",
            "chunk_index": 1,
            "distance": 0.60,
            "similarity": 0.40,
        },
    ]
    query = "how do I bake lasagna?"
    system, user = build_prompt(query, fake_retrieved)

    assert isinstance(system, str) and system.strip()
    assert isinstance(user, str) and user.strip()

    # System rules
    assert "This question is outside of my learning scope" in system, (
        "system prompt must include the exact abstention phrase — the model "
        "needs to refuse with this wording verbatim."
    )
    assert "[" in system and "]" in system, (
        "system prompt should mention bracket citations like [1] / [2]."
    )

    # User is a sandwich: sources -> question -> reminder
    assert query in user, "user prompt must contain the actual query"
    for hit in fake_retrieved:
        assert hit["text"] in user, (
            f"user prompt must include the source text: {hit['text']!r}"
        )

    # The reminder at the bottom should touch the context rule.
    # (We check a common word so implementations can phrase it freely.)
    tail = user[-400:].lower()
    assert "context" in tail, (
        "user prompt should end with a short reminder that touches the "
        "'context' rule (sandwich pattern)."
    )


# ------------------------------------------------------------------
# 5 + 6. Render
# ------------------------------------------------------------------

def _fake_result(answer_text):
    retrieved = [
        {
            "text": "Bake at 375F for 45 minutes.",
            "source": "lasagna.md",
            "recipe_id": "lasagna",
            "chunk_index": 2,
            "distance": 0.20,
            "similarity": 0.80,
        },
        {
            "text": "Rest for 15 minutes before cutting.",
            "source": "lasagna.md",
            "recipe_id": "lasagna",
            "chunk_index": 3,
            "distance": 0.25,
            "similarity": 0.75,
        },
        {
            "text": "Chill dough 30 minutes.",
            "source": "chocolate-chip-cookies.md",
            "recipe_id": "chocolate-chip-cookies",
            "chunk_index": 1,
            "distance": 0.55,
            "similarity": 0.45,
        },
    ]
    # Derive `sources` from [n] markers the way an honest implementation would.
    import re
    cited_ns = sorted({int(m) for m in re.findall(r"\[(\d+)\]", answer_text)})
    sources = [
        {"n": n, **retrieved[n - 1]}
        for n in cited_ns
        if 1 <= n <= len(retrieved)
    ]
    return {
        "answer": answer_text,
        "retrieved": retrieved,
        "sources": sources,
    }


def test_render_with_citations():
    result = _fake_result(
        "Bake it at 375F for 45 minutes [1], then rest for 15 minutes [2]."
    )
    rendered = render(result)

    assert isinstance(rendered, str)
    assert "Sources (cited)" in rendered, (
        "rendered output should include a 'Sources (cited)' header when the "
        "answer contains [n] markers."
    )
    # Only the two cited sources should appear — not the third.
    assert "lasagna.md" in rendered
    # The uncited cookies chunk should NOT be in the cited block.
    # (It's fine if the text doesn't appear anywhere.)
    assert "chocolate-chip-cookies.md" not in rendered, (
        "cited block must only list the chunks the [n] markers point at, "
        "not every retrieved chunk."
    )


def test_render_without_citations_fallback():
    # Abstention path: no [n] markers in the answer.
    result = _fake_result("This question is outside of my learning scope")
    rendered = render(result)

    assert isinstance(rendered, str)
    assert "Sources" in rendered, (
        "fallback must still show a Sources block (not 'Sources (cited)')."
    )
    assert "Sources (cited)" not in rendered, (
        "when no [n] markers are present, do NOT label the block 'Sources (cited)'."
    )
    # Fallback should list ALL retrieved chunks.
    assert "lasagna.md" in rendered
    assert "chocolate-chip-cookies.md" in rendered, (
        "fallback must list every retrieved chunk, including the ones "
        "that would not have been cited."
    )


# ------------------------------------------------------------------
# 7 + 8. End-to-end (network, skipped without keys)
# ------------------------------------------------------------------

@pytest.fixture(scope="module")
def populated_collection():
    """Ingest all 5 recipes into a scratch Chroma collection.

    Shared across the two end-to-end tests so we only pay the embedding
    cost once. Skipped automatically when JINA_API_KEY is not set.
    """
    if not os.environ.get("JINA_API_KEY"):
        pytest.skip("JINA_API_KEY not set — skipping end-to-end tests.")

    tmp = tempfile.mkdtemp(prefix="chroma_test_")
    collection = get_or_create_collection(path=tmp, name="recipes_test")
    recipes = load_recipes(RECIPES_DIR)
    ingest(collection, recipes)
    yield collection


@pytest.mark.skipif(
    not os.environ.get("JINA_API_KEY"),
    reason="JINA_API_KEY not set",
)
def test_end_to_end_with_jina(populated_collection):
    hits = retrieve(populated_collection, "how long do I bake lasagna", k=5)

    assert isinstance(hits, list) and len(hits) > 0
    for h in hits:
        assert {"text", "source", "recipe_id", "chunk_index",
                "distance", "similarity"} <= set(h.keys())

    top = hits[0]
    assert top["recipe_id"] == "lasagna", (
        f"expected top-1 retrieval to be from 'lasagna', got "
        f"{top['recipe_id']!r}. Full top-k recipe_ids: {[h['recipe_id'] for h in hits]}"
    )


@pytest.mark.skipif(
    not (os.environ.get("JINA_API_KEY") and os.environ.get("GROQ_API_KEY")),
    reason="needs both JINA_API_KEY and GROQ_API_KEY",
)
def test_end_to_end_with_groq(populated_collection):
    result = answer("how long do I bake lasagna?", populated_collection, k=5)

    assert isinstance(result, dict)
    assert {"answer", "sources", "retrieved"} <= set(result.keys())
    assert isinstance(result["answer"], str) and result["answer"].strip()

    text = result["answer"]
    assert "375" in text or "45" in text, (
        "answer should mention the lasagna bake temperature (375) or time "
        f"(45), got: {text!r}"
    )
