# Lesson 3 · Chunking That Doesn't Destroy Meaning

Lesson 1 gave you a vector. Lesson 2 gave you a place to put millions of them. This one teaches you the missing step between "I have a PDF" and "I can embed it" — **chunking**: slicing a long document into pieces small enough that each piece is still *about something*. You compared three strategies (fixed-size, recursive with overlap, semantic) on a real Paul Graham essay, watched semantic — the cleverest of the three — actually lose to recursive on a real query, and confirmed it against the 2026 Vecta benchmark (~69% recursive vs ~54% semantic). The production rule that falls out: **recursive + 10–20% overlap is the default**, and you only switch to anything fancier when your own eval set proves it helps.

## Concepts

- **Why long docs must be chunked** — two failure modes from lesson 1 collide here. (1) Every embedding model has a max input window; oversized input is rejected or silently truncated. (2) Mean pooling averages per-token vectors into one final vector, so a 10,000-word essay becomes a single point in vector space that isn't really *about* anything specific anymore. That's **semantic dilution** — "watering down" meaning by averaging across too many topics.
- **Fixed-size chunking** — the caveman splitter. Cuts every N characters with no awareness of content. Cuts mid-word, mid-sentence, mid-paragraph. Use as a baseline only, or for structured inputs like log lines, sensor readings, chat turns where cuts don't matter. For prose: a disaster.
- **Recursive chunking with overlap** — the industry default. Try the cleanest separator first, fall back to finer ones if a piece is still too big. Glue an overlap from the previous chunk onto each chunk so cross-boundary thoughts survive.
- **Separator hierarchy** — `["\n\n", "\n", ". ", " ", ""]`, ordered best-to-worst by *meaning preservation*: paragraph → line → sentence → word → character. The recursive splitter walks this list and picks the first separator present in the current sub-piece. The empty string is the safety net for pathological inputs (e.g., a 600-char URL with no whitespace).
- **Overlap as a "previously on..." recap** — every chunk after the first is prefixed with the last N chars of the previous chunk. Without it, a chunk that begins mid-thought has noisy embedding because the model can't see the antecedent. With ~80 chars of overlap on a 500-char chunk (16%), the embedding gets a hint of the context it's continuing.
- **The overlap U-curve** — overlap quality is non-monotonic. Below ~10%: lose the context bridge. Above ~25%: three failure modes kick in — (1) semantic dilution from chunks that are 50% previous-chunk content, (2) duplicate retrieval where adjacent chunks share most of their text and crowd out distinct ideas in the top-k, (3) score inflation where cosine scores compress and ranking becomes noisy. Sweet spot: **10–20%**.
- **Semantic chunking** — embed every sentence, compute cosine distance between every consecutive pair, and cut at the biggest gaps. Sounds smart. Costs ~100x more API calls (one per sentence vs one per final chunk).
- **Percentile threshold** — instead of hardcoding "cut whenever distance > 0.3" (which fails across corpora — scientific papers cluster tight, blog posts drift), use the **Pth percentile of this document's own distances**. The 90th percentile = the cutoff above which only the top 10% of biggest gaps live. Adapts per-document, no per-corpus tuning. Lever: lower percentile = more cuts = smaller chunks.
- **Semantic's two failure modes** — it can fail at *both* ends of the size distribution. (A) Doc drifts heavily → many 40–80 token fragments → LLM starves for context. (B) Doc is uniform → no big gaps appear → 4000-char chunks that suffer the lesson-1 mean-pooling dilution. Percentile responds to the *shape* of the distance distribution, not absolute chunk size — so neither failure mode is fixable by tuning the percentile alone. Production semantic chunkers bolt on `max_chunk_size`, `min_chunk_size`, and `buffer_size` to plug both holes.
- **Chunk metadata for citations** — every chunk carries `text`, `source`, `position`, `char_range` (start, end into the original doc), and `parent_doc_id`. Without these you cannot render *"According to cities_and_ambition.md, paragraph 5..."* to a user. **Provenance** = the internal chain (chunk → parent doc → source file); citation = what you render from that chain. Skip metadata now, bolt it on in pain later.
- **The 2026 industry reality** — recursive ~69%, semantic ~54%, fixed ~48% on real long-form retrieval (Vecta, Feb 2026; Vectara NAACL 2025 confirms the same pattern). The 15-point gap is the difference between a production-ready retriever and one that needs more work. Recursive wins because every chunk is consistently big enough to carry context and overlap covers boundary cases. Consistency beats clever-but-fragile.

## Artifacts

- `agent-1/` — the 9-step Diffity tour. Three-way comparison (fixed / recursive / semantic) on PG's *Cities and Ambition* (~17,000 chars, ~45 paragraphs). Single query — *"what makes a city ambitious"* — run against all three top-3 lists. Hard empirical confirmation: semantic produced both failure modes in one run (a 55-char fragment AND a 3939-char monster); recursive's range was 181–564 chars across 46 chunks. Semantic's top-1 had the highest cosine score of any chunk in any strategy (0.853) — and was 74 characters of section header, useless to an LLM. Score did not equal usefulness.
- `user-1/` — your **FAQ retriever**. Recursive chunking + Chroma persistence + Jina embeddings + full citation metadata + idempotent ingest. The `query_faq` returns dicts with `score`, `text`, `source`, `position`, `char_range` (reassembled from the flattened `char_start`/`char_end` Chroma scalars). End-to-end: chunk → embed → store → query → cited top-3. The tests' `from main import (...)` block is the spec contract — every name stubbed at module level first.
- `learnings.md` — 11 deep Q&A entries (namedtuples, citations, overlap U-curve, NLTK, percentile mechanics, post-chunking pipeline, semantic dilution at chunk scale, hands-on agent-1 run analysis, the for-loop+recursion design choice, full walkthroughs of `chunk_recursive` and `chunk_semantic`) plus a 5-question end-of-lesson quiz.

## Code patterns to remember

```python
# 1. Recursive chunker — for-loop picks the right separator at THIS level,
#    recursion zooms into stubborn sub-pieces with the FINER separator list.
def chunk_recursive(text, source, parent_doc_id, size=500, overlap=80):
    seps = ["\n\n", "\n", ". ", " ", ""]

    def split_with_separator(s, seps):
        if len(s) <= size:
            return [s]
        for sep in seps:
            if sep == "":
                return [s[i:i + size] for i in range(0, len(s), size)]
            if sep in s:
                parts = s.split(sep)
                rebuilt = []
                for p in parts:
                    if len(p) <= size:
                        rebuilt.append(p)
                    else:
                        # recurse with finer seps only — can't try the one we just used
                        rebuilt.extend(split_with_separator(p, seps[seps.index(sep) + 1:]))
                # greedy-merge — pack pieces back up to `size` so we don't end with fragments
                merged, buf = [], ""
                for p in rebuilt:
                    candidate = (buf + sep + p) if buf else p
                    if len(candidate) <= size:
                        buf = candidate
                    else:
                        if buf:
                            merged.append(buf)
                        buf = p
                if buf:                      # trailing-buffer flush — easy to forget
                    merged.append(buf)
                return merged
        return [s]

    raw_chunks = split_with_separator(text, seps)

    # outer pass: prepend overlap from RAW prev (not chunk[i-1].text — would compound)
    # and bookkeep char_range against the original document
    chunks, cursor = [], 0
    for i, piece in enumerate(raw_chunks):
        body = (raw_chunks[i - 1][-overlap:] + piece) if i > 0 and overlap > 0 else piece
        start = text.find(piece, cursor)
        if start == -1:
            start = cursor
        end = start + len(piece)
        cursor = end
        chunks.append(Chunk(body, source, i, parent_doc_id, (start, end)))
    return chunks
```

```python
# 2. Semantic chunker — sentences → embed → consecutive distances →
#    percentile threshold → walk-and-cut with seeded `current` + trailing flush.
def chunk_semantic(text, percentile=90):
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    if len(sentences) < 2:
        return [Chunk(text, ...)]                          # bail as one chunk

    sentence_vecs = embed_texts(sentences)                  # the expensive step
    distances = [1.0 - cosine_sim(sentence_vecs[i], sentence_vecs[i+1])
                 for i in range(len(sentences) - 1)]
    threshold = np.percentile(distances, percentile)

    chunks, current = [], [sentences[0]]                    # seed first sentence
    for i, dist in enumerate(distances):
        if dist > threshold:                                # cut!
            chunks.append(Chunk(" ".join(current), ...))
            current = []
        current.append(sentences[i + 1])
    if current:                                             # trailing flush — required
        chunks.append(Chunk(" ".join(current), ...))
    return chunks
```

```python
# 3. Chroma metadata is scalars-only — flatten char_range tuple on the way IN,
#    reassemble it on the way OUT.
collection.add(
    ids=[f"{c.parent_doc_id}-{c.position}" for c in chunks],
    documents=[c.text for c in chunks],
    embeddings=vectors.tolist(),
    metadatas=[
        {
            "source": c.source,
            "parent_doc_id": c.parent_doc_id,
            "position": c.position,
            "char_start": c.char_range[0],   # tuple → two scalars
            "char_end": c.char_range[1],
        }
        for c in chunks
    ],
)

# Reassemble in query_faq:
return [
    {
        "score": 1.0 - float(dist),                                    # distance → similarity
        "text": doc,
        "source": meta["source"],
        "position": int(meta["position"]),
        "char_range": (int(meta["char_start"]), int(meta["char_end"])),  # back to tuple
    }
    for doc, dist, meta in zip(docs, dists, metas)
]
```

```python
# 4. Idempotent ingest — same guard as lesson 2. Never re-embed.
def ingest_faq(collection, faq_path):
    if collection.count() > 0:
        return collection.count()             # load-and-skip on restart
    text = Path(faq_path).read_text()
    chunks = chunk_recursive(text, source=SOURCE_NAME, parent_doc_id=PARENT_DOC_ID)
    vectors = embed_texts([c.text for c in chunks])
    collection.add(...)
    return len(chunks)
```

## Watch-outs

- **`from main import (...)` IS the spec.** Same trap as lessons 1 and 2. Open `test_main.py` first, read the import block, stub every name (`Chunk`, `COLLECTION_NAME`, `chunk_recursive`, `embed_texts`, `get_or_create_collection`, `ingest_faq`, `query_faq`) at module level *before* writing any logic. If pytest's collection step fails, no test can run.
- **`argparse` belongs INSIDE `main()`, never at module top.** Module-level `parse_args()` runs at import time and breaks pytest. Burned by this in lesson 1.
- **`get_or_create_collection` MUST be at module level.** Tests import it by name. Inlining it in `main()` makes `from main import get_or_create_collection` fail at collection. Burned by this in lesson 2.
- **Don't forget the trailing-buffer flush in greedy merge.** The merge loop only flushes when adding the next piece would cross `size`. Whatever's still in `buf` after the loop ends needs a final `if buf: merged.append(buf)`. Without it, the document's tail silently disappears.
- **Don't forget the trailing flush in the semantic cutting loop either.** The loop only flushes on cuts; the final `current` buffer needs an `if current: chunks.append(...)` after the loop.
- **Overlap from `raw_chunks[i-1]`, not `chunks[i-1].text`.** Otherwise overlap compounds — chunk 5 ends up carrying tails from chunks 1+2+3+4 stacked together. Use the un-overlapped raw piece as the source.
- **`char_range` should track the un-overlapped piece.** If both adjacent chunks claim the overlap range as their own, you get duplicate citations pointing at the same source span.
- **Semantic chunking has TWO failure modes, not one.** Too-tiny chunks (LLM starves for context) AND too-giant chunks (mean-pooling dilution). Lowering the percentile only addresses (A) and only when the doc has next-biggest gaps to promote. Uniform documents produce giant chunks regardless of percentile.
- **The overlap U-curve has THREE failure modes on the high side.** Dilution, duplicate retrieval, score inflation. The duplicate-retrieval one is the worst because it's invisible — scores look healthy, diversity has collapsed. Sweep overlap from 0 to 30% on your eval set; the curve is usually flat between 10% and 20%.
- **Score does not equal usefulness.** A 74-char "section header" chunk can score 0.853 (the highest in the run) and still be useless to an LLM because there's nothing to generate from. Always inspect the chunks themselves, not just the cosine numbers.
- **Re-embed chunks even after semantic chunking already embedded sentences.** The sentence vectors are vectors of *individual sentences*; you need vectors of the *joined chunks*. Different objects, different vectors (mean-pooling effect).

## The 2026 reality check (the lesson's mic drop)

Semantic chunking *sounds* like it should win. It's the cleverest algorithm. It adapts. It cuts where a human editor would cut. And yet:

- **Vecta benchmark, Feb 2026** — recursive 512-token: ~69% retrieval quality. Semantic chunking: ~54%. Fixed-size: ~48%.
- **Vectara, NAACL 2025** — same pattern on a different eval.

Why semantic underperforms: when documents drift rapidly (PG essays, blog posts) it cuts often, producing 40–80 token fragments that look crisp in isolation but starve the LLM for context at generation time. When documents are uniform (legal contracts, dense papers) it barely cuts at all, producing giant chunks that suffer mean-pooling dilution. Both failure modes are invisible at chunking time and only show up at retrieval+generation time.

Recursive sidesteps the whole tradeoff with one design choice: hard-cap every chunk at ~500 chars with ~80 chars of overlap. Never giant (no dilution). Rarely starved (overlap covers boundary cases). Not adaptive — *consistent*. Consistency beats clever-but-fragile.

**Production rule.** Recursive + 10–20% overlap is the default. Pick it first. Build your eval set. Reach for semantic only when *your* eval on *your* corpus shows it actually helps. Never because it sounds smarter.

## What's next

**Lesson 4 — Retrieval + Generation: Your First RAG Loop.** The pipeline becomes complete: chunk → embed → store → retrieve → **generate**. You'll build the prompt-construction layer that takes the cited chunks from `query_faq`, stuffs them into a Claude prompt with explicit citation markers, and renders the answer with `[Source: faq.md, position N]` footnotes. Topics: prompt templates for retrieval-augmented context, citation rendering, the *"I don't know"* path when retrieval is weak (knowing when *not* to answer is half of trustworthy RAG), and basic recall@k evaluation on a tiny query/expected-answer set so you stop guessing and start measuring. By the end you'll have a working end-to-end RAG loop where the answers point back at the chunks they came from.
