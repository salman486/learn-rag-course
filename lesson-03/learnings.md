# Lesson 3 · Chunking That Doesn't Destroy Meaning

## QA

### Q1 · What is a `namedtuple` in Python?

**Context:** Step 2 of agent-1's tour, where we define
```python
Chunk = namedtuple("Chunk", ["text", "strategy", "position", "char_range", "source", "parent_doc_id"])
```

**Answer:**
A `namedtuple` is Python's lightweight way of saying *"I want a struct"* — a tuple where every position also has a **name**, so you can access fields by label instead of by index.

Compare:

```python
# Plain tuple — access by index, painful to read
c = ("the text...", "fixed", 0, (0, 500), "essay.txt", "cities")
c[0]  # "the text..." — what does position 0 mean? you have to remember

# namedtuple — access by name, self-documenting
Chunk = namedtuple("Chunk", ["text", "strategy", "position", "char_range", "source", "parent_doc_id"])
c = Chunk("the text...", "fixed", 0, (0, 500), "essay.txt", "cities")
c.text       # "the text..."
c.strategy   # "fixed"
c[0]         # still works — it IS a tuple underneath
```

**Three key properties:**

1. **Immutable.** Still a tuple under the hood, so `c.text = "new"` raises an error. If you want to "change" a field, you create a new `Chunk` with `c._replace(text="new")`. This is a *feature* for chunks — once a chunk is produced, it's a fact, not a draft.
2. **Zero boilerplate** vs. a regular class or `@dataclass`. One line defines the whole shape.
3. **The first string arg is the type name used in `repr`.** When you `print(c)`, it shows `Chunk(text='...', strategy='fixed', ...)`. Best practice: make the variable name (`Chunk =`) match the string literal (`"Chunk"`) — otherwise debugging output lies to you.

**When to reach for it:**
- Any time you'd have written `return (x, y, z)` and had to remember what `result[2]` means three functions later.
- Lightweight data-carrying objects flowing through a pipeline (splitter → embedder → retriever).

**When to reach for something else:**
- Need mutable fields → use `@dataclass`.
- Need type hints on fields → use `typing.NamedTuple` (same idea, class-style syntax, adds annotations).
- Need methods and real behavior → use a regular class.

**Production analogue:** in real RAG code you'll often see `@dataclass(frozen=True)` or Pydantic `BaseModel` used for the same purpose — we picked `namedtuple` here because it's the lowest-ceremony option and the lesson is about *chunks* not *data classes*.

---

### Q2 · What does "citation" mean in a RAG context?

**Context:** Step 2 of the tour — *"This is what makes citations possible."*

**Answer:**

**Plain English.** A citation is a reference to a source, used to back up a claim. You see them everywhere:

- Research papers: *"Smith et al. (2020) found that..."*
- Wikipedia: footnotes after every sentence
- Court rulings: *"See §2 of the 1974 Act..."*
- Student essays: the bibliography at the end

The purpose is always the same — **let the reader verify where a claim came from**.

**In RAG.** Same idea, automated. When your RAG system generates an answer, it does so using retrieved chunks. A citation is the metadata that lets the UI render something like:

> "The blue whale is the largest animal ever to live. **[Source: `cities_and_ambition.md`, paragraph 5]**"

That *[Source: ...]* block is only renderable if every chunk carries `source`, `parent_doc_id`, and `position` metadata — which is exactly why step 2 of the tour cared about the `Chunk` namedtuple's fields.

**Why it matters in production:**

1. **Trust.** Users don't blindly accept LLM answers. Without citations, RAG output is a black box saying *"trust me."* With citations, it's *"trust me — or click through and check."*
2. **Hallucination defense.** LLMs fabricate. If the answer claims *"blue whale weighs 300 tons"* but the cited chunk says 200 tons, you (or your eval pipeline) catch the drift. No citation = no signal.
3. **Compliance.** In regulated domains (legal, medical, finance), citations aren't optional. A customer-support RAG that can't show *which policy* an answer came from cannot ship.

**Analogy:** the answer is the purchase, the citation is the receipt that proves the purchase actually happened.

**Connection to provenance:** citations are the *visible output* of provenance tracking. Provenance is the internal chain (chunk → parent doc → source file); the citation is what you render to the user from that chain.

---

### Q3 · Can too much overlap *hurt* retrieval quality?

**Context:** Step 4 of the tour (recursive chunking) — the experiment prompt says *"Try `overlap=200`. Chunks get fatter. Your vector DB stores more duplicated text. In production this is a cost/quality tradeoff you will tune with an eval set."* Salman asked: not just a cost issue — won't bigger chunks also hurt quality via dilution?

**Answer:**

Yes. Overlap vs. quality is a **U-curve**, not a monotonic "more = better." Too little overlap loses cross-boundary context; too much hurts quality in three distinct ways:

**1. Semantic dilution (the one Salman spotted).**
Overlap extends each chunk beyond its nominal size. `chunk_size=500` + `overlap=80` = effective ~580 chars (16% extension — modest). `chunk_size=500` + `overlap=400` = effective ~900 chars, with 80% being the *previous* chunk's content. The embedding averages it all in via mean pooling (lesson 1 callback), so the vector becomes dominated by old content and loses focus on this chunk's actual topic.

**2. Duplicate retrieval (the biggest, least-obvious hit).**
Heavy overlap means adjacent chunks share most of their text. When a query matches a passage that lives in the overlap region, you retrieve chunks N and N+1 back-to-back in your top-k, both scoring high for the same reason.

Concrete example — query: *"ambition in Silicon Valley"*
- With `overlap=80`: one chunk contains that passage, retrieved cleanly at #1.
- With `overlap=400`: the same passage appears in chunks 5, 6, and 7, all scoring ~0.82. Your top-5 becomes three slots of near-duplicates and two of something else. You've crowded out distinct relevant chunks from your retrieval budget.

This is the worst failure mode because it's invisible unless you inspect your top-k. The scores look healthy; the *diversity* has collapsed.

**3. Score inflation / loss of discrimination.**
When identical text appears in multiple chunks, cosine scores compress — many chunks look equally good. The retriever can't tell which is the *actual* best match; ranking becomes noisy and downstream reranking has less signal to work with.

**Why the 10–20% sweet spot exists.**
Small enough to bridge the *"previously on..."* context gap without:
- meaningfully diluting the vector,
- crowding top-k with near-duplicates,
- flattening the score distribution.

Below ~10%: you lose the context bridge. Above ~25%: the three effects above kick in hard.

**How you actually tune it in production.**
Build an eval set of ~50–200 query/expected-answer pairs on your real corpus. Sweep overlap from 0 to 30% and measure recall@k + diversity (e.g., pairwise cosine similarity within the top-k — you want it *low*, meaning the top-k chunks are distinct from each other). The curve is usually flat between 10% and 20%, which is why that range is the default.

**Takeaway:** overlap is one of the few places in RAG where the naive "more = better" intuition breaks. Treat it like seasoning — a pinch helps, a cup ruins the dish.

---

### Q4 · What is NLTK?

**Context:** Step 5 of the tour (semantic chunking) — *"…it avoids pulling in NLTK."*

**Answer:**

**NLTK = Natural Language Toolkit.** The OG Python library for natural language processing, around since 2001. Pre-deep-learning Swiss Army knife: sentence splitting, word tokenization, POS tagging, stemming, parsing, sentiment analysis.

**Why it's mentioned here.** The standard "good" sentence splitter in Python is `nltk.sent_tokenize()`, which handles edge cases our regex breaks on:

```python
import nltk
nltk.download('punkt_tab')  # one-time model download
from nltk.tokenize import sent_tokenize

sent_tokenize("Mr. Smith went to the U.S.A. He liked it.")
# → ["Mr. Smith went to the U.S.A.", "He liked it."]   ← correct

# Our regex butchers this:
import re
re.split(r'(?<=[.!?])\s+', "Mr. Smith went to the U.S.A. He liked it.")
# → ["Mr.", "Smith went to the U.S.A.", "He liked it."]   ← wrong: splits on "Mr."
```

NLTK uses a trained statistical model (**Punkt**) that learned which periods end sentences vs. which are abbreviations. It's the "right" way.

**Why we deliberately didn't use it in agent-1:**
1. Heavy install — `pip install nltk` is chunky, plus a separate `nltk.download('punkt_tab')` call to fetch a few MB of model data. Friction in a teaching project.
2. Distracts from the lesson — this lesson is about chunking, not sentence splitting. A short regex keeps focus on the algorithm.
3. PG essays use few abbreviations, so the regex's failure mode rarely fires on this corpus.

**2026 production landscape:**

| Tool | When to use |
| --- | --- |
| **`spaCy`** | Modern default. Fast, clean API: `nlp(text).sents`. Most new RAG pipelines pick this. |
| **`syntok`** | Lightweight, accurate, no model download. |
| **NLTK** | Common in academic code + older codebases. Reliable, slow, well-documented. |
| **Just regex** | Fine for prototypes and corpora without heavy abbreviation use. |
| **`pysbd`** | Specialized "sentence boundary detector" — high accuracy across many languages. |

**Mental model:** NLTK : NLP :: jQuery : web frontends. Foundational, everyone learned it once. Modern projects often reach for something newer (spaCy / transformers / React) but it's still everywhere in the wild — you'll absolutely run into it in inherited codebases.

---

### Q5 · How does the percentile-based threshold actually decide chunk boundaries?

**Context:** Step 5 of the tour (semantic chunking) — *"Find the percentile-based threshold (line 128): the 90th percentile of all distances. In plain English: 'the biggest 10% of gaps in the essay'."*

**Answer:**

**Step 1 — what "all distances" means.**

After embedding every sentence, compute cosine distance between every **consecutive pair**:

```
sentence 1  ↔  sentence 2   →  distance d₁
sentence 2  ↔  sentence 3   →  distance d₂
sentence 3  ↔  sentence 4   →  distance d₃
...
sentence 99 ↔  sentence 100 →  distance d₉₉
```

100 sentences → 99 distance numbers. Each says: *how much does the topic shift between these two adjacent sentences?* Small = same topic. Big = pivot.

**Step 2 — what "percentile" means.**

Sort the 99 distances smallest → largest. The **Pth percentile** is the value where P% of distances sit *below* it and (100-P)% sit above. The **90th percentile = the cutoff above which only the top 10% live.**

**Step 3 — worked example.**

10 sentences, 9 distances:
```
raw:    [0.05, 0.08, 0.12, 0.07, 0.45, 0.10, 0.06, 0.38, 0.09]
                                  ↑                       ↑
                            big pivot              another pivot
sorted: [0.05, 0.06, 0.07, 0.08, 0.09, 0.10, 0.12, 0.38, 0.45]
```

| Percentile | Cutoff (≈) | Cuts | Chunks |
|---|---|---|---|
| 50 (median) | 0.09 | 5 | 6 small |
| 80 | 0.38 | 2 | 3 |
| **90** | **0.45** | **1** | **2** |
| 99 | 0.45 | 0–1 | 1 giant |

**Lever:** lower percentile = more cuts = smaller chunks. Higher percentile = fewer cuts = bigger chunks.

**Step 4 — why percentile instead of an absolute threshold.**

Hardcoding *"cut whenever distance > 0.3"* fails across corpora:

| Document type | Typical distance range | "Cut at 0.3" result |
|---|---|---|
| Scientific paper (tight focus) | 0.05–0.15 | Zero cuts — one giant chunk |
| Casual blog post (drifts) | 0.10–0.60 | Cuts constantly — tiny chunks |
| News article | 0.10–0.30 | A few reasonable cuts |

You'd hand-tune forever.

**Percentile sidesteps it.** *"Give me the top 10% of pivots in **this specific document**."*

- Scientific paper: 90th percentile might be 0.14 → cuts at this paper's biggest gaps.
- Blog post: 90th percentile might be 0.48 → cuts at that post's biggest gaps.
- Roughly the same chunk *count*, scaled to each document's own structure.

This is why percentile is the default in LangChain's `SemanticChunker`, LlamaIndex's `SemanticSplitterNodeParser`, and most production semantic chunkers.

**Step 5 — the trap (sets up the lesson's mic drop).**

Percentile guarantees a *consistent fraction* of cuts, but that fraction is a knob with no clearly-right setting. 90th means 10% of gaps are cuts. On a 100-sentence essay that's ~10 cuts → ~11 chunks of ~9 sentences each. Sounds reasonable.

But in fast-drifting essays where the author pivots every 3–4 sentences, the "biggest gaps" may still be small *absolute* distances — the splitter cuts at *relatively* big jumps that are *absolutely* tiny. You get arbitrarily-sized fragments instead of meaningful topic groupings.

**That is one of the failure modes behind the Vecta 2026 finding (recursive 69% vs. semantic 54%).** The percentile-based cutoff is statistically clean but blind to whether the cuts actually correspond to *human-meaningful* topic shifts. On documents with mild, continuous drift, it produces too many small chunks of dubious semantic value.

---

### Q6 · After chunking, what does the rest of the retrieval pipeline actually do?

**Context:** Step 6 of the tour — Salman wasn't sure what happens after `chunk_semantic` returns. Common confusion: thinking that the output is still "sentences."

**Answer:**

**Misconception to clear up first:** after semantic chunking, the output is **NOT sentences**. It's multi-sentence **chunks** — sentences that flowed together get joined back into a single text string per chunk.

```
sentences:  s1, s2, s3, s4, s5, s6, s7, s8, s9, s10
                              ↑                ↑
                       big gap (cut)    big gap (cut)

chunks:    [s1+s2+s3+s4]   [s5+s6+s7+s8]   [s9+s10]
               chunk 0          chunk 1        chunk 2
```

Line 135 in agent-1: `joined = " ".join(current)` — that's the chunk text. The sentence vectors from line 121 are **only used to compute distances and find boundaries**, then thrown away.

**The full pipeline after chunking (`main()`, lines 198–216):**

```python
# 1. Run chunkers — produces three lists of Chunk objects
fixed_chunks     = chunk_fixed(text, size=500)
recursive_chunks = chunk_recursive(text, size=500, overlap=80)
semantic_chunks  = chunk_semantic(text, percentile=90)

# 2. Embed the QUERY once → one vector
query_vec = embed_texts([QUERY])[0]   # QUERY = "what makes a city ambitious"

# 3. Embed every CHUNK per strategy → three batches of vectors
fixed_vecs     = embed_texts([c.text for c in fixed_chunks])
recursive_vecs = embed_texts([c.text for c in recursive_chunks])
semantic_vecs  = embed_texts([c.text for c in semantic_chunks])

# 4. Rank: cosine-compare query vs every chunk vector, top-3
print_top("fixed",     top_k(query_vec, fixed_chunks,     fixed_vecs))
print_top("recursive", top_k(query_vec, recursive_chunks, recursive_vecs))
print_top("semantic",  top_k(query_vec, semantic_chunks,  semantic_vecs))
```

**`top_k` (lines 172–175) is the actual search:**

```python
def top_k(query_vec, chunks, chunk_vecs, k=3):
    scored = [(cosine_sim(query_vec, v), c) for v, c in zip(chunk_vecs, chunks)]
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:k]
```

Three lines:
1. **Score** every chunk: `(similarity, chunk)` pairs.
2. **Sort** by similarity, descending.
3. **Slice** the top 3.

Same math as lesson 1's hand-rolled cosine loop. Chroma (lesson 2) hides this behind `.query()` but the math is identical.

**One sentence summary:**

> Chunk the document → embed each chunk → embed the query → cosine-compare query against all chunk vectors → return the top-k highest-scoring chunks.

That's RAG retrieval.

**Important detail — why we re-embed the chunks even though semantic chunking already embedded sentences:**

Sentence vectors (line 121) are vectors of *individual sentences*. We need vectors of the *joined chunks* — semantically different objects. Embedding `"Sentence 1"` alone produces a different vector than embedding `"Sentence 1 + Sentence 2 + Sentence 3"` together (mean pooling effect from lesson 1). So lines 210–212 re-embed the joined chunks for retrieval.

**Real production note:** in lessons 4–5 we'll replace this hand-rolled top_k with a vector DB call (Chroma, Pinecone, etc.) that does the same thing at scale with HNSW. The conceptual pipeline doesn't change — just the storage and search become specialized.

---

### Q7 · Can semantic chunks get too big and suffer the same embedding-dilution problem from lesson 1?

**Context:** Salman connected lesson 1's semantic-dilution insight (mean pooling blurs meaning when text is too long) to semantic chunking and asked whether the same failure mode applies, and whether lowering the percentile threshold reliably controls it.

**Answer:**

Yes — and this is one of the hidden weaknesses of semantic chunking.

**The core problem.**
Semantic chunking has **no hard size cap** by default. Fixed-size chunking caps at 500 chars. Recursive caps at 500. Semantic only cuts on big inter-sentence distances. If 50 consecutive sentences all flow with small distances (uniform topic, smooth writing), they all glue together into **one chunk** that could be 5000+ characters. The embedding is mean-pooled mush — exactly the dilution problem from lesson 1.

**Why "lower the percentile" is only a partial fix.**

Lowering the percentile adds more cuts — but doesn't uniformly shrink chunks. It promotes the **next-biggest** gaps to "cut" status. In a section where 50 sentences all have small-but-similar distances (no relative pivots), there are no "next biggest" gaps to promote. That whole section stays as one giant chunk no matter how low the percentile goes — until the percentile is so low that cuts become essentially arbitrary.

The asymmetry: **percentile responds to the *shape* of the distance distribution, not to absolute chunk size.** Uniformly-flowing documents produce giant chunks regardless of percentile setting.

**How production semantic chunkers solve it.**

They bolt **hard size caps** on top of percentile logic:

- **`max_chunk_size`** — force a cut if the running chunk exceeds N chars/tokens, even with no big gap.
- **`min_chunk_size`** — merge tiny chunks into the next one to avoid context starvation.
- **`buffer_size`** — compare *windows* (e.g., 3-sentence rolling windows) instead of single sentences, so a single weird sentence doesn't trigger a false cut.

Both LangChain's `SemanticChunker` and LlamaIndex's `SemanticSplitterNodeParser` expose these. Our agent-1 implementation skipped them deliberately to keep the algorithm visible.

**The two-failure-mode picture (this is the real lesson).**

Semantic chunking can fail at **both ends** of the size distribution:

| Failure mode | Trigger | Symptom |
|---|---|---|
| **Too many tiny chunks** | Percentile too low, or doc drifts heavily | LLM starves for context (the Vecta benchmark finding) |
| **Too few giant chunks** | Percentile too high, or doc is uniform | Embedding dilution from mean pooling |

Finding a percentile that avoids both depends on the document's specific distance distribution — varies per corpus, per author, per genre. Defeats the "set it and forget it" appeal.

**Why recursive wins, restated.**

Recursive chunking sidesteps the whole tradeoff with one design choice: **hard-cap every chunk at ~500 chars/tokens.** You never get giant chunks (no dilution). With 80-char overlap, you rarely get context-starved chunks either. It's not adaptive — it's *consistent*. And consistency, on real documents, beats clever-but-fragile.

**Production lesson:** semantic chunking is the more sophisticated tool, recursive is the more reliable one. Sophistication isn't free — it costs you robustness at the edges of the size distribution.

---

### Q8 · Hands-on — what the agent-1 run on PG's "Cities and Ambition" actually showed

**Context:** Salman ran `python3 main.py` on the agent-1 project. Real output, real data, on a 17,184-char / ~4,296-token essay.

**Chunk distribution (the picture):**

```
fixed       35 chunks   mean  490c   min  184c   max   500c     ← flat & predictable
recursive   46 chunks   mean  449c   min  181c   max   564c     ← tight cluster
semantic    20 chunks   mean  856c   min   55c   max  3939c     ← extreme spread
```

Semantic produced **both** failure modes from Q7 in a single run:
- 55-char chunk → context starvation
- 3939-char chunk → mean-pooled dilution

Recursive's 181–564 range = nothing too small, nothing too big.

**Top-3 quality for query "what makes a city ambitious":**

| Strategy | Top-1 (score) | Quality |
|---|---|---|
| Fixed | pos=0, 0.796 — opening paragraph (full context) | ~1,400c of focused, multi-angle passages across all 3 hits |
| Recursive | pos=45, 0.778 — closing + same opening tied | Same shape as fixed — coherent answer ready for an LLM |
| Semantic | pos=0, **0.853** — *"Cities and Ambition by Paul Graham Great cities attract ambitious people."* | 74-char "header" hit; hit #2 = 201c intro; hit #3 = a **3939-char monster** with anaphora ("Now I understand what she meant…") referring to a *previous* chunk that didn't retrieve |

**The teaching moment.** Semantic's top hit had the *highest cosine score of any chunk in any strategy* (0.853). Pure embedding-similarity ranking declared it the winner. But it's 74 characters — basically a section header. An LLM handed that chunk would have **nothing to answer with**. Score doesn't equal usefulness.

This is the failure mode the Vecta benchmark surfaced: semantic chunking optimizes for "retrievable" (small focused chunks score crisply) at the expense of "useful for generation" (small chunks have no context to pass to the LLM).

**Side-by-side numbers for the same 3-hit budget:**

| Strategy | Total useful char count in top-3 | Coherence |
|---|---|---|
| Fixed | ~1,500 chars across 3 distinct relevant passages | High |
| Recursive | ~1,400 chars across 3 distinct relevant passages | High |
| Semantic | ~275 chars + one 3939-char dump dominated by tangents | Low (but high cosine scores!) |

**Empirical confirmation** of the lesson's thesis: recursive 512-char + overlap is the production default not because it's clever, but because it produces chunks that are *consistently the right size* — big enough to carry context, small enough not to dilute. Semantic's adaptive cuts produce chunks that score well in isolation but fail when fed to an LLM.

---

### Q9 · Why does `split_with_separator` need BOTH a `for sep in seps` loop AND recursion? Aren't they doing the same thing?

**Context:** Reading the recursive chunker in `agent-1/main.py` line 52+. The function has both a for-loop iterating through separators AND recursive self-calls. Salman asked whether the recursion alone could handle everything.

**Answer:**

They solve two **different** problems:

| Component | Job | Axis |
|---|---|---|
| `for sep in seps` loop | "Which separator should I use *right now*?" — finds the first separator that actually exists in *this* string | **horizontal** (pick a tool) |
| Recursion | "This sub-piece is still too big after splitting — try finer tools on it" | **vertical** (zoom in) |

**The for-loop is an if/elif cascade in disguise.**

Every branch inside the loop body returns, so the loop never iterates more than once in a normal call:

```
if "\n\n" is in s: split on \n\n, return
elif "\n" is in s: split on \n, return
elif ". " is in s: split on ". ", return
elif " " is in s:  split on " ", return
else:              hard char split, return
```

Its purpose is to **skip absent separators** — if the string has no `\n\n` (e.g., single-paragraph doc), the loop falls through to `\n`, then `". "`, etc. Without this skip mechanism, hardcoding "always try `\n\n` first" would loop forever on single-paragraph input.

**Recursion handles oversized sub-pieces.**

After the for-loop picks a separator and splits, you may still have parts bigger than `size`. The recursive call:
- Operates on **one sub-piece** at a time, not the whole document.
- Gets a **shorter separator list** (`seps[seps.index(sep)+1:]` = the finer ones only), so it can't try the separator that just failed.

Without recursion, oversized sub-pieces would silently exceed `size`.

**Concrete example** — `size=10`, `text = "Para one.\n\nThis is a much longer second paragraph here."`:

```
Top-level call:
  for-loop search: "\n\n" in text? YES → commit, split.
  parts = ["Para one.", "This is a much longer second paragraph here."]
                                ↑ 45 chars, too big! → RECURSE

Recursive call on the oversized part, seps = ["\n", ". ", " ", ""]:
  for-loop search inside recursion:
    "\n" in part?  NO → skip
    ". " in part?  NO → skip
    " " in part?   YES → commit, split into words.
  All word-sized pieces fit → greedy-merge up to 10 chars → return.

Back at top level: merge the small "Para one." with the recursive result.
```

The top-level for-loop found the cleanest separator available there. The recursion let the deeper level **find a different cleanest separator** for a stubborn sub-piece.

**What breaks if you remove either:**

- **Remove the for-loop**: hardcoding "always try `\n\n` first" fails on inputs with no `\n\n` at all — recursion would never make progress, infinite loop or no-op.
- **Remove the recursion**: oversized sub-pieces stay oversized; final chunks can exceed `size` arbitrarily.

**Mental model anchor:** the for-loop picks a tool from the toolbox; recursion zooms in on a stubborn piece and reaches into the toolbox again with the finer half of the tools.

---

### Q10 · Walkthrough: how `chunk_recursive` works (agent-1/main.py lines 52–114)

**Big picture in one sentence:** *split the text into pieces small enough to fit, using the cleanest separator that works at each level, then glue an overlap from the previous chunk onto each chunk.*

**The setup**
```python
separators = ["\n\n", "\n", ". ", " ", ""]
```
Hierarchy from cleanest to last-resort: paragraph → line → sentence → word → character.

**Inner function `split_with_separator(s, seps)` — does one job: return a list of pieces, each ≤ `size`.**

1. If string fits → return `[s]`.
2. Walk separators in order. For the first one that's present in `s`:
   - Split on it.
   - For each part, if it fits keep it; if not, recurse with the **finer** separators only.
   - **Greedy-merge** the pieces back up to `size` (so we don't end with sentence-sized fragments).
3. If no separator works (rare) → return `[s]` as-is.

**The greedy merge (the second clever part):**

Without it, splitting `". "` on a 3000-char doc would give 50 sentence-sized chunks of ~60 chars. Too small. The merge walks the parts and accumulates them into a buffer, flushing whenever adding the next piece would cross `size`:

```
parts:  [200, 150, 80, 300, 400]   size=500
  buf=""→200→350→430              (200+150+80, all fit with sep glue)
  +300 → 734 too big → flush "430", start buf="300"
  +400 → 704 too big → flush "300", start buf="400"
  end → flush "400"
result: 3 chunks ≈ ["430", "300", "400"], packed near 500.
```

**Outer logic — overlap and metadata:**

After splitting, walk `raw_chunks` and for each piece:
- Prepend the last `overlap` chars of the **previous raw chunk** (the "previously on..." recap). Use `raw_chunks[i-1][-overlap:]`, NOT `chunks[i-1].text` — otherwise overlap compounds recursively.
- Compute `char_range = (start, end)` by `text.find(piece, cursor)` — points into the original document, not into the chunk-with-overlap. Citation territory.

**Three "wait, why?" details:**

1. **Why overlap from raw_chunks, not chunks?** Avoids overlap-of-overlap stacking. Chunk 5 should carry only chunk 4's tail, not tails from 1+2+3+4.
2. **Why does `char_range` track the raw piece, not piece+overlap?** Two adjacent chunks would otherwise both claim the overlap range → duplicate citations.
3. **Why is greedy merge necessary?** Splitting always produces small parts; the merge step packs them up to `size` so chunks aren't unnecessarily fragmentary.

**The whole algorithm in 4 lines of English:**

1. If the string fits, return it as one chunk.
2. Otherwise, split on the cleanest separator present. If a sub-piece is still too big, recurse with the finer separators.
3. Greedily merge pieces back together up to `size`.
4. For each chunk, prepend an overlap tail from the previous chunk and tag it with metadata.

---

### Q11 · Walkthrough: how `chunk_semantic` works (agent-1/main.py lines 116–162)

**Big picture in one sentence:** *split into sentences, embed each one, find the gaps where consecutive sentences are most semantically different, and cut at those gaps.*

**Step 1 — split into sentences:**
```python
sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
```
Regex with **lookbehind** `(?<=[.!?])`: split on whitespace that immediately follows `.`, `!`, or `?`. Cleans whitespace and drops empties. Known weakness: trips on `"Mr. Smith"` → splits "Mr." as a sentence. Acceptable for most prose.

**Step 2 — edge case:** if <2 sentences, return the whole text as one chunk and bail.

**Step 3 — embed every sentence in one Jina batch.** Expensive: ~100 sentences = 100 vectors. The other strategies only embed the final chunks.

**Step 4 — compute consecutive distances:**
```python
for i in range(len(sentences) - 1):
    sim = cosine_sim(sentence_vecs[i], sentence_vecs[i+1])
    distances.append(1.0 - sim)   # cosine distance
```
N sentences → N−1 distances. `distances[i]` is the gap between sentence `i` and sentence `i+1`. Small = same topic. Big = pivot.

**Step 5 — find threshold:** `np.percentile(distances, 90)` returns the value above which only the top 10% of distances sit.

**Step 6 — the cutting loop:**
```python
chunks, current = [], [sentences[0]]   # seed with first sentence
for i, dist in enumerate(distances):
    if dist > threshold:               # cut!
        flush current as chunk
        current = []
    current.append(sentences[i + 1])   # always append next sentence
```

State trace, 5 sentences with distances `[0.05, 0.45, 0.10, 0.38]`, threshold=0.40:

```
initial:           current = [s0]
i=0, dist=0.05  →  no cut. current = [s0, s1]
i=1, dist=0.45  →  CUT! flush "s0 s1". current=[]. append s2 → [s2]
i=2, dist=0.10  →  no cut. current = [s2, s3]
i=3, dist=0.38  →  no cut. current = [s2, s3, s4]
After loop: current = [s2, s3, s4]   ← still has stuff
```

**Step 7 — trailing flush:** the loop only flushes on cuts, so the final group sits in `current`. The `if current:` block flushes it as the last chunk. Without this, the last chunk would silently disappear.

**Step 8 — char_range bookkeeping (appears twice):**
```python
joined = " ".join(current)
start = text.find(joined[:30], cursor_start) if joined else cursor_start
end = start + len(joined)
```
Why search for only the **first 30 chars**? Because `" ".join(current)` produces clean single-space separation, but the source might use `\n` or `\n\n`. The full joined string isn't a literal substring of source, so we search for just the first 30 chars (which usually start with the first sentence verbatim).

**Three "wait, why?" details:**

1. **Why `dist > threshold` (strict) and not `>=`?** With `np.percentile`'s linear interpolation, the threshold rarely equals an actual distance, so `>` and `>=` usually agree. Knob choice; both are common. Slightly less aggressive cutting with `>`.
2. **Why is `current = [sentences[0]]` seeded outside the loop?** There's no distance "before" sentence 0 to evaluate. Sentence 0 is special — it always opens the first chunk. The loop appends every subsequent sentence after evaluating the gap that came before it.
3. **Why does the trailing flush exist?** The loop only flushes on cuts. After the last distance, no cut decision is made. Without the trailing flush the last chunk would be lost.

**The whole algorithm in 4 lines of English:**

1. Split text into sentences. Bail as one chunk if <2.
2. Embed sentences. Compute distance between each consecutive pair.
3. Find Pth percentile of distances → threshold.
4. Walk distances: at each one above threshold, flush running buffer as chunk; always append next sentence; flush remainder at end.

---

## Quizzes

### Q1 — Why can't you embed a 10,000-word document as a single vector?

Two failure modes:
1. **Window limits** — every embedding model has a max input size; over-the-limit input is either rejected or silently truncated.
2. **Semantic dilution** — mean pooling averages per-token vectors into one final vector. The longer the input, the more averaging happens, so the resulting vector loses focus on any specific topic. The signal drowns in the average.

Fix: chunking. Slice the document into pieces small enough that each piece is still *about something*, embed each separately, retrieve the relevant pieces at query time.

---

### Q2 — In the recursive separator hierarchy `["\n\n", "\n", ". ", " ", ""]`, why is `\n\n` first and `""` last?

Best-to-worst by *meaning preservation*:

- `\n\n` (paragraph) — usually a complete thought; cleanest cut.
- `\n` (line) — preserves dialog turns / list items.
- `". "` (sentence) — still readable; can split related sentence pairs.
- `" "` (word) — at least no mid-word cuts.
- `""` (character) — last resort, surgically butchers prose.

The recursive splitter tries the cleanest separator first. Only when a sub-piece is still too big after splitting does it fall to the next-finer separator (recursion). The empty string is the safety net for pathological inputs (e.g., a 600-char URL with no whitespace).

---

### Q3 — Your colleague suggests overlap=50% of chunk size to "preserve more context." Three reasons not to.

1. **Semantic dilution** — the chunk's effective text becomes 50% previous-chunk content; the embedding gets dominated by the wrong content.
2. **Duplicate retrieval** — adjacent chunks share half their text, so a query that hits the overlap region pulls multiple near-duplicate chunks into the top-k. Crowds out distinct ideas, gives the LLM less diversity.
3. **Score inflation / loss of discrimination** — when identical text appears in many chunks, cosine scores compress; the retriever can no longer rank meaningfully.

Sweet spot: **10–20% overlap** — enough to bridge the "previously on..." context gap, not enough to trigger the three failure modes above.

---

### Q4 — Explain the 90th-percentile threshold in semantic chunking. What exactly does it pick out?

Percentile is a ranking concept: *"the value above which only the top X% sit."*

In semantic chunking:
1. Compute cosine distance between every consecutive sentence pair → list of N-1 distances.
2. The 90th percentile of those distances = the cutoff above which only the top 10% of *biggest* gaps live.
3. Anywhere a sentence-pair gap is ≥ that cutoff, that's a chunk boundary.

So you're saying *"cut wherever consecutive sentences are unusually different — the top 10% of unusual."* Why percentile, not an absolute threshold like 0.3? Because the right absolute cutoff depends on the document's distance distribution. A scientific paper has tightly-clustered distances (0.05–0.15); a casual blog post drifts wildly (0.10–0.60). Percentile adapts to *each document's own structure* — you always cut at the relatively-biggest gaps for that doc, no per-corpus tuning required.

---

### Q5 — Vecta Feb 2026 benchmark: recursive 512-token scores ~69%, semantic ~54%, on real long documents. Why does semantic — the more "sophisticated" method — underperform?

Two failure modes, opposite ends of the size distribution:

**Failure mode A — too many tiny chunks.** When a document drifts rapidly (PG essays, blog posts), semantic cuts often. Result: many 40–80 token fragments. Each fragment scores high in isolation (it's tightly about one thing) — but when handed to the LLM, the chunk has no surrounding context. *"Now I understand what she meant"* is in a different chunk. The LLM **starves** for context. Answers shallower, hallucinations rise.

**Failure mode B — too few giant chunks.** When a document is uniform (legal contract, dense technical paper), no big inter-sentence gaps appear. Semantic cuts almost nowhere. Result: 4000-character chunks that suffer the same mean-pooling **dilution** from lesson 1. Embedding becomes mush, retrieval can't find anything specific.

Recursive sidesteps both ends with one design choice: **hard size cap** at ~500 chars. Never giant (no dilution), and with ~80-char overlap, rarely starved. Not adaptive — *consistent*. On real benchmarks, consistency beats clever-but-fragile.

**Production rule:** start with recursive + 10–20% overlap as your default. Earn the right to switch to semantic only when *your* eval set shows it helps on *your* corpus.



