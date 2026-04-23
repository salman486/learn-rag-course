"""Self-check tests for the FAQ retriever challenge.

Run with:
    pytest test_main.py -v

Tests that hit Jina are skipped automatically when JINA_API_KEY is unset.
Chroma-backed tests use the `tmp_path` fixture so they never touch your
real ./faq_data directory.

The import block below IS the spec contract. If a name is missing or
mistyped in main.py, every test in this file fails at collection time —
that's the lesson 2 trap (`get_or_create_collection` undefined). Read
this list first; stub everything in main.py before writing any logic.
"""

import os
from pathlib import Path

import pytest

from main import (
    Chunk,
    COLLECTION_NAME,
    COLLECTION_PATH,
    PARENT_DOC_ID,
    SOURCE_NAME,
    chunk_recursive,
    embed_texts,
    get_or_create_collection,
    ingest_faq,
    query_faq,
)


needs_jina = pytest.mark.skipif(
    not os.environ.get("JINA_API_KEY"),
    reason="JINA_API_KEY not set — export it to run these tests.",
)


# ---------- fixtures --------------------------------------------------------


@pytest.fixture
def synthetic_text():
    """A 3000-ish char document with paragraph + sentence structure."""
    paragraph = (
        "Recursive chunking walks a separator hierarchy. It tries the "
        "coarsest separator first, then falls back to finer ones. The "
        "production default is recursive with overlap, which preserves "
        "local context across chunk boundaries. Semantic chunking is a "
        "more expensive alternative that splits on embedding-distance "
        "spikes between adjacent sentences. In practice, recursive wins "
        "on most retrieval benchmarks because it maintains paragraph-sized "
        "context windows that LLMs actually want to read."
    )
    # ~600 chars per paragraph. 6 paragraphs ≈ 3.6k chars with separators.
    return "\n\n".join(paragraph for _ in range(6))


@pytest.fixture
def fresh_collection(tmp_path):
    """Hermetic Chroma collection in a tmp dir — never touches ./faq_data/."""
    return get_or_create_collection(path=str(tmp_path / "chroma"), name="test_chunks")


@pytest.fixture
def faq_path():
    """Real path to the bundled FAQ corpus."""
    return str(Path(__file__).parent / "data" / "faq.md")


# ---------- import / contract ----------------------------------------------


def test_imports_and_constants():
    """Every name in the import list resolved. Constants have expected types."""
    assert SOURCE_NAME == "faq.md"
    assert PARENT_DOC_ID == "support-faq"
    assert COLLECTION_PATH == "./faq_data"
    assert COLLECTION_NAME == "faq_chunks"
    # Chunk should be a namedtuple-like with these fields.
    assert hasattr(Chunk, "_fields")
    assert set(Chunk._fields) == {
        "text", "source", "position", "parent_doc_id", "char_range",
    }


# ---------- chunk_recursive -------------------------------------------------


def test_chunk_recursive_size_constraint(synthetic_text):
    """No chunk should be wildly larger than `size + overlap`."""
    chunks = chunk_recursive(
        synthetic_text, source="syn.txt", parent_doc_id="syn-1", size=500, overlap=80,
    )
    assert len(chunks) >= 2, "synthetic text should split into multiple chunks"
    for c in chunks:
        # overlap may push slightly over size, but not unboundedly.
        assert len(c.text) <= 500 + 80 + 50, (
            f"chunk too large: len={len(c.text)} pos={c.position}"
        )


def test_chunk_recursive_metadata_populated(synthetic_text):
    """Every chunk carries source, parent_doc_id, sequential position, char_range."""
    chunks = chunk_recursive(
        synthetic_text, source="syn.txt", parent_doc_id="syn-1", size=500, overlap=80,
    )
    for i, c in enumerate(chunks):
        assert c.source == "syn.txt"
        assert c.parent_doc_id == "syn-1"
        assert c.position == i, f"position not sequential: chunk {i} has pos={c.position}"
        assert isinstance(c.char_range, tuple) and len(c.char_range) == 2
        start, end = c.char_range
        assert isinstance(start, int) and isinstance(end, int)
        assert start < end, f"char_range not start<end: {c.char_range}"


def test_chunk_recursive_covers_document(synthetic_text):
    """First chunk starts at 0, last chunk reaches the end (within slack)."""
    chunks = chunk_recursive(
        synthetic_text, source="syn.txt", parent_doc_id="syn-1", size=500, overlap=80,
    )
    assert chunks[0].char_range[0] == 0, (
        f"first chunk should start at 0, got {chunks[0].char_range}"
    )
    assert chunks[-1].char_range[1] >= len(synthetic_text) - 10, (
        f"last chunk ends at {chunks[-1].char_range[1]} but text is {len(synthetic_text)} chars"
    )


def test_chunk_recursive_overlap_actually_overlaps(synthetic_text):
    """For consecutive chunks, the start of chunk[i] should sit near the end
    of chunk[i-1] minus the overlap window. We're tolerant: `near` means
    within 2x the overlap (separator boundaries shift things slightly)."""
    chunks = chunk_recursive(
        synthetic_text, source="syn.txt", parent_doc_id="syn-1", size=500, overlap=80,
    )
    if len(chunks) < 2:
        pytest.skip("not enough chunks to test overlap")
    for i in range(1, len(chunks)):
        prev_end = chunks[i - 1].char_range[1]
        curr_start = chunks[i].char_range[0]
        # The new chunk should start at-or-before the end of the previous one
        # (when overlap > 0), or at most `overlap` chars after it (if your
        # implementation tracks ranges of the un-overlapped piece).
        assert curr_start <= prev_end + 80, (
            f"chunk {i} starts at {curr_start} but chunk {i-1} ended at {prev_end} — "
            "overlap doesn't appear to be applied"
        )


# ---------- get_or_create_collection ---------------------------------------


def test_get_or_create_collection_idempotent(tmp_path):
    """Two calls with the same path+name return the same logical collection."""
    path = str(tmp_path / "chroma")
    c1 = get_or_create_collection(path=path, name="idem_test")
    count_before = c1.count()
    c2 = get_or_create_collection(path=path, name="idem_test")
    count_after = c2.count()
    assert count_after == count_before, (
        f"second call changed count: {count_before} -> {count_after}"
    )
    # Both handles see the same row count (basic sanity).
    assert c1.count() == c2.count()


# ---------- ingest_faq ------------------------------------------------------


@needs_jina
def test_ingest_faq_idempotent(fresh_collection, faq_path):
    """Calling ingest_faq twice should not duplicate rows or re-embed."""
    n1 = ingest_faq(fresh_collection, faq_path)
    assert n1 > 0, "first ingest should add at least one chunk"
    assert fresh_collection.count() == n1
    n2 = ingest_faq(fresh_collection, faq_path)
    assert n2 == n1, f"re-ingest should return same count: {n1} vs {n2}"
    assert fresh_collection.count() == n1, "count changed on second ingest"


# ---------- query_faq -------------------------------------------------------


@needs_jina
def test_query_faq_shape_contract(fresh_collection, faq_path):
    """Returns top_k dicts with the agreed keys and reasonable score range."""
    ingest_faq(fresh_collection, faq_path)
    results = query_faq(fresh_collection, "how do I cancel my account", top_k=3)
    assert isinstance(results, list)
    assert len(results) == 3, f"expected 3 results, got {len(results)}"
    required_keys = {"score", "text", "source", "position", "char_range"}
    for hit in results:
        assert isinstance(hit, dict)
        assert required_keys.issubset(hit.keys()), (
            f"missing keys: {required_keys - set(hit.keys())}"
        )
        assert isinstance(hit["text"], str) and hit["text"]
        assert isinstance(hit["position"], int)
        assert isinstance(hit["source"], str)
        # char_range should round-trip as a (start, end) pair of ints.
        cr = hit["char_range"]
        assert len(cr) == 2 and all(isinstance(x, int) for x in cr)
        # cosine sim ∈ [-1, 1]; cosine distance ∈ [0, 2]. Be tolerant.
        assert -1.0 <= float(hit["score"]) <= 2.0, (
            f"score outside expected cosine range: {hit['score']}"
        )
