# Lesson 8 — Advanced Chunking: Contextual Retrieval, Parent-Doc, and Late Chunking


> This file is the exact, verbatim copy of the Diffity tour content for lesson 8. Use it as your study notes — it mirrors what the tour shows step-by-step in the browser.

---

## Intro

Recursive chunking has a quiet failure mode you have not seen yet — the chunk by itself does not say what it is *about*.

Open `data/techniques/maillard-reaction.md` and read paragraph 3:

> *This is why a wet steak refuses to brown. As long as water is pooling on the surface, that water boils off at 212°F and steals away every joule of extra energy you give it.*

That paragraph is one chunk. The word "Maillard" never appears in it. Neither does "reaction" or "browning chemistry." The chunk relies on **anaphora** — the technical term for "this/that/it" referring back to something said earlier — and the antecedent ("the Maillard reaction") lives two paragraphs up.

When you embed that chunk you get a vector for *"why a wet steak refuses to brown"* — not a vector for *"the Maillard reaction"*. A user query like *"at what temperature does the Maillard reaction kick in for steak crust?"* embeds near the topic word that the chunk does not contain. Retrieval misses or buries the right chunk.

Three fixes ship in production today, at three different cost / latency points:

- **Contextual retrieval** (Anthropic, Sept 2024) — an LLM writes a 50-100 token blurb describing where the chunk sits in its parent doc; prepend before embedding AND BM25.
- **Parent-document retrieval** — index small "child" chunks for matching, return larger "parent" chunks for the LLM at generation time.
- **Late chunking** (Jina, 2024) — embed the whole document with long-context attention, then mean-pool token vectors per chunk so each chunk vector already "knows" the rest.

We will build all three side by side, run the same queries against each, and watch the failure-rate numbers. Spoiler: on this corpus, the result is not what Anthropic's blog post would lead you to expect. That is a teaching moment, not a bug.

**What to expect**

1. The new corpus — anaphora-heavy technique articles where naive chunking should bite.
2. The four strategies as code — dispatch + each `index_*` function in turn.
3. Anthropic's exact contextual prompt + the prompt-caching cost math.
4. Parent-doc child↔parent linking schema + retrieval-time hydration.
5. Late chunking via Jina v3 `late_chunking=true`.
6. Side-by-side eval results — and the honest answer to "which one should I ship?"

**Gloss**

- **anaphora** — *literally a Greek word meaning "carrying back."* Linguists use it for any word that points back to something already named — pronouns ("it"), demonstratives ("this", "that method"), definite articles when they refer to a previously-mentioned thing ("the reaction"). *Here*: the failure mode where a chunk's meaning depends on a noun introduced in an earlier chunk that this chunk no longer contains.
- **antecedent** — *literally "going before"* (Latin). The thing a pronoun refers back to.
- **mic drop** — *the gesture of confidently dropping the microphone after a powerful statement.* *Here*: the surprising finding at the end of the lesson.
- **ship (verb)** — *to release or deploy something to real users.* Not the boat.
- **bite** (verb, idiomatic) — *to come into effect with consequences,* like a regulation that "bites" once enforced. *Here*: a failure mode that "bites" is one that actually causes measurable damage on this corpus.

---

**Anchored on `lesson-08/agent-1/data/techniques/maillard-reaction.md` (L7-L9):**

## Step 1 — The corpus that bites

This is the paragraph the chunker most likely cuts on. After recursive chunking it lands as one ~600-character chunk that contains the words *browning, caramelization, protein partner, 280°F, 330°F, pyrolysis* — but not *Maillard* and not *reaction*. The topic word lives at the top of the doc, two paragraphs away.

We added four such articles under `data/techniques/` (Maillard reaction, emulsification, bechamel/roux, pasta water). Each names its core concept clearly only in the title and opening paragraph, then refers to it through pronouns and demonstratives in every later paragraph: "this browning," "the reaction," "such temperatures," "a fragile balance," "the trick."

The second corpus, under `data/recipes/`, is the same five recipe markdowns from lessons 4-7. Recipes are mostly self-contained — each chunk repeats *lasagna*, *cookies*, *miso ramen* often enough that anaphora rarely bites. We keep them so the eval can tell us *where each strategy actually helps* and *where it does not*.

Nine docs total. Small enough to fit in your head; varied enough that the four strategies behave differently across them.

**Gloss**

- **demonstrative** — *grammatical name for "this/that/these/those."* These words point at something — they "demonstrate" — without naming it. *Here*: the words that drag a chunk's meaning back to text the chunk no longer contains.
- **self-contained** — *standing on its own without external support.* *Here*: a chunk whose meaning is intelligible without reading any other chunk in the corpus.

---

**Anchored on `lesson-08/agent-1/chunking_v2.py` (L75-L80):**

## Step 2 — Four strategies, four collections

One corpus, four Chroma databases on disk. Each strategy gets its own path so they coexist and we can query any of them at will.

- **naive** — recursive chunker, embed what falls out, into `chroma_data_naive/`.
- **contextual** — same chunks, but each one carries a 50-100 token LLM-generated blurb prepended before embedding. Stored in `chroma_data_contextual/`.
- **parent** — two collections inside `chroma_data_parent/`. `parent_children` (small chunks, ~300 chars) is what we search. `parent_parents` (large chunks, ~1500 chars) is what we return. Linked by a `parent_chunk_id` on every child.
- **late** — same recursive splits as naive, but embedded with Jina v3's `late_chunking=true` so each chunk vector is computed in full-document context. Stored in `chroma_data_late/`.

The dispatch happens through `index_with_strategy(strategy, docs)` — covered later in the tour. Reading top-down, the file walks each strategy in order: helpers, naive, contextual, parent, late, dispatch.

A design choice worth flagging: BM25 is wired up only for naive and contextual. Parent-doc returns parents at retrieval time and BM25 over parent text would muddy the comparison. Late chunking is a vector-only technique by definition. Keeping the strategies clean makes the eval easier to read.

**Gloss**

- **dispatch** — *literally "to send off,"* used since the 19th century for sending messages or commands. *Here*: a function that picks which strategy to run based on a string argument and routes to the right `index_*` function.
- **coexist** — *to exist together at the same time.* *Here*: all four indexes can be on disk simultaneously without overwriting each other, so eval can iterate them.

---

**Anchored on `lesson-08/agent-1/chunking_v2.py` (L137-L172):**

## Step 3 — Naive: the baseline

Every technique we are about to add is measured against THIS. Naive chunking is recursive splitter → embed each piece → store in Chroma. No LLM. No second collection. No clever embedder flag. Just chunks.

The code mirrors lesson 7's `retrieval.py` almost line for line, with two small upgrades: chunks now carry a `corpus` tag in metadata so we can slice the eval by recipes vs. techniques, and we record `char_start`/`char_end` so we can find each chunk back in its source file.

Idempotent ingestion — the `if collection.count() > 0: return collection` guard — is the same pattern from lesson 2. Re-running `python3 main.py --strategy naive --query "..."` does not re-embed anything. The eval relies on this: it builds all four indexes once at startup, then runs ten-plus queries against each.

Hold this picture in your head. The next three strategies are all about adding ONE specific kind of help to this baseline.

**Gloss**

- **idempotent** — *literally "same power"* (Latin). Mathematicians use it for an operation that gives the same result no matter how many times you apply it: `f(f(x)) = f(x)`. *Here*: re-running the indexing function does not change the index after the first run; the work happens once.
- **slice** (verb, idiomatic) — *to cut a thin piece off something larger.* *Here*: filtering a dataset down to a subset by some attribute, like "slice the eval by corpus = recipes."

---

**Anchored on `lesson-08/agent-1/chunking_v2.py` (L89-L98):**

## Step 4 — Contextual retrieval: Anthropic's exact prompt

This is the prompt as published in Anthropic's September 2024 announcement, copied verbatim. Three things make it work:

1. The **whole document** goes in the `<document>` tag. Yes, the whole thing. Every chunk gets the full document repeated. (We will pay for this in a moment — and that is exactly the cost prompt-caching solves.)
2. The chunk we want to situate goes in the `<chunk>` tag.
3. The model is told to write *only* the context, *only* succinctly. No preamble, no signoff, no "Here is the context." Just the blurb.

When this works, the LLM produces something like *"This paragraph is from the section 'When the chemistry kicks in' of an article about the Maillard reaction; it explains why a wet steak refuses to brown."* That blurb gets prepended to the chunk before we embed it AND before we put it in the BM25 index.

The blurb does two jobs at once. Dense embedding now has the topic word *Maillard* and the section heading *"When the chemistry kicks in"* mixed into the chunk's vector — the embedding moves toward queries that mention those concepts. BM25 picks up the topic word too — keyword search of "Maillard reaction temperature" now matches the chunk lexically as well as semantically.

Why "succinct"? Long context blurbs dilute the original chunk's signal. Anthropic's research found 50-100 tokens is the sweet spot. Less and you do not solve anaphora. More and the original chunk's text gets averaged away.

**Gloss**

- **succinct** — *briefly and clearly expressed; concise.* From Latin *succingere*, "to gird up" — to tuck up your robes so you can move without tripping. *Here*: the blurb has to be short on purpose; long ones water down the chunk's own signal.
- **dilute** — *to weaken by adding something else,* like adding water to juice. *Here*: a long context blurb mathematically averages with the chunk vector — too long and the blurb dominates, the original chunk's meaning gets drowned out.
- **preamble** — *introduction or preface.* *Here*: the unwanted polite stuff at the start of an LLM response — "Sure, here is your context:" — that we explicitly tell the model not to write.

---

**Anchored on `lesson-08/agent-1/chunking_v2.py` (L195-L245):**

## Step 5 — Contextual indexing: one LLM call per chunk

Look at `_build_contextual_chunks`. We start with the same naive chunks, then for each one we hand the whole-doc + chunk to the LLM and get back a context blurb. We cache every blurb to `.context_cache.json` on disk so re-runs cost nothing — at our pace it took 13 minutes to generate 85 blurbs.

The pacing is sequential on purpose. Free-tier Groq has a tokens-per-minute window (~12k for the 8B model we use). Each call sends ~600 tokens (whole doc + chunk + prompt) and gets back ~75. Eight chunks per minute keeps us under the limit; fanning out with threads just produces more 429s, not more throughput.

Down at `index_contextual` the pattern is identical to naive — except the chunk text we embed and BM25-index is `f"{ctx}

{c.text}"`. The original chunk is preserved in metadata as `original_chunk` and the blurb separately as `prepended_context`, so eval can reconstruct what we embedded vs. what the LLM should see at generation time.

This distinction matters in production. **You embed the contextual version. You feed the original to the generator.** The blurb is for retrieval; it is not part of the answer.

**Gloss**

- **fan out** (idiomatic) — *to spread out from a central point,* like a hand-held fan opening from one rivet to many ribs. *Here*: parallelizing one job into many concurrent worker threads.
- **throughput** — *the rate at which something passes through a system.* *Here*: completed LLM calls per second. Increasing concurrency does not raise throughput when a rate limit is the bottleneck.
- **bottleneck** — *the narrow neck of a bottle that limits how fast liquid can flow out.* *Here*: the slowest stage of a pipeline; everything else has to wait for it.

---

**Anchored on `lesson-08/agent-1/chunking_v2.py` (L183-L199):**

## Step 6 — Why prompt caching is what makes this affordable

The naive cost of contextual retrieval is brutal. For a 200-page book chunked into 8,000 chunks, you would send the **entire book** in 8,000 separate LLM calls. With a typical book at 100,000 tokens that is 800 million input tokens — at Claude Haiku's $0.80 per million, $640 per book before you have written a single answer.

Prompt caching is the load-bearing trick. Anthropic's API lets you mark the document portion of the prompt as cached. The first call with that document does a "cache write" at 1.25× the input price. Every subsequent call within five minutes that uses the same cached prefix pays only **0.10× the input price** for the cached portion — a 90% discount.

Now the math: cache-write the document once at $0.80 × 1.25 = $1/M, then run the 8,000 chunk-specific calls at $0.80 × 0.10 = $0.08/M for the document text. The 100K-token book contextualizes for roughly $1, not $640. That is the famous "$1 per million doc tokens" number from Anthropic's blog.

**This project uses Groq, not Anthropic.** Groq Llama-3.1-8B-instant is what you have a key for, and it has automatic prefix caching too — you do not have to mark anything as cached. On nine docs and 85 chunks the savings are negligible regardless of provider. The technique scales the same way at production volumes; what matters is that you SHARE the source document as a cached prefix across the N chunk-specific calls within it.

**Gloss**

- **load-bearing** — *literally an architectural term for a wall that holds up the floor or roof above.* If you knock it out, the building collapses. *Here*: the trick that makes the whole technique economically viable; without it, contextual retrieval is too expensive to ship.
- **prefix** — *something added to the front.* In LLM caching, the prefix is the part of the prompt the cache stores: anything before the cache breakpoint, identical across calls.
- **pay (verb, idiomatic)** — *to bear the cost or consequence of.* *Here*: "we will pay for this" = we will absorb the cost or pain caused by sending the whole doc each time.

---

**Anchored on `lesson-08/agent-1/chunking_v2.py` (L244-L290):**

## Step 7 — Parent-doc retrieval: search small, return big

Different failure mode, different fix. The contextual approach assumes the chunk is the right size — it just lacks context. Parent-doc assumes the opposite: the chunk we embed is too small to give the LLM enough to answer with, but making it bigger ruins retrieval precision.

The trick is to use **two sizes**. Small "child" chunks (~300 chars here) for the dense index — these match queries precisely because they are tightly scoped. Larger "parent" chunks (~1500 chars) for the LLM at generation time — these surround the child with enough context to actually answer.

This is `_build_parent_children`. For every doc, we first split into ~1500-char parents (no overlap — parents tile the document). Then within each parent, we re-split into ~300-char children with 40-char overlap. Every child carries `parent_chunk_id` in metadata, linking back to its parent.

The IDs encode the hierarchy: `<doc_id>::P<idx>::C<idx>`. Three parts. Document, parent index within document, child index within parent. You can read any child ID and tell which parent it belongs to.

We store children and parents in **two separate Chroma collections** sharing the same `chroma_data_parent/` path. The children get real embeddings and BM25-able text. The parents get a placeholder embedding (we never search them) — Chroma just needs *some* vector per row, even if it is unused.

**Gloss**

- **tile** (verb) — *to cover a surface with non-overlapping pieces,* like floor tiles. *Here*: parents cover the document end-to-end with no overlap, so each piece of the doc lives in exactly one parent.
- **scope** / **scoped** — *literally the area within a telescope's view.* *Here*: a tightly scoped chunk is one that talks about exactly one specific thing — narrow scope makes it match precise queries cleanly.
- **placeholder** — *something put in temporarily to hold a spot,* like a missing piece in a jigsaw puzzle replaced with cardboard. *Here*: a vector we have to provide because Chroma's schema demands it, even though we never query against it.

---

**Anchored on `lesson-08/agent-1/chunking_v2.py` (L357-L389):**

## Step 8 — Parent-doc retrieval: hydrating child to parent

Query time. The user asks something, we embed it, search the **children** collection, take the top hits, and then "hydrate" — fetch the parent each hit belongs to and return THAT instead.

Look at `search_parent`. We over-fetch children (top_k × 4) because one parent can swallow many of its children — if our top-5 children all live in two parents, we want to keep looking for diverse parents below the top-5. The dedup-by-parent-id loop builds an ordered list of *unique parents*, with each parent's score being the best score among its matched children.

The scoring choice matters. We could have used `mean(child_scores)` per parent or `sum(child_scores)`. We picked `max` because the cleanest signal is "did at least one child of this parent match the query strongly?" If three children of the same parent match, that is evidence the parent is relevant — but we are not trying to weight relevance by how many children matched; we want to keep diverse parents in the result.

What the LLM finally sees is a list of **large, surrounding-context-rich parent chunks**. The child got the precision; the parent gives the LLM enough to actually answer.

When this shines: legal text where the answer is in one sentence but you need the surrounding clause to interpret it. Long technical specs where one paragraph references "the previously-defined function" and you need the function definition too. Books with chapter/section structure where the parent boundary maps to a real semantic unit.

**Gloss**

- **hydrate** — *literally "to add water to,"* like rehydrating dried fruit. In software, "hydrating" a record means filling in details that were stored as a thin reference — fetching the full data behind an ID. *Here*: the search returns child IDs with `parent_chunk_id` in metadata; we look up the parent text from those IDs.
- **dedup** (short for deduplicate) — *to remove duplicates.* *Here*: many children of the same parent show up in the top results; dedup-by-parent-id keeps only the first (best-scoring) occurrence.
- **swallow** (idiomatic) — *to take in completely,* like swallowing food. *Here*: a parent "swallows many children" means many child chunks belong to the same parent; one parent contains many children.
- **diverse** — *varied; covering different things.* *Here*: result diversity = returning chunks from different sources rather than five chunks all from the same doc.

---

**Anchored on `lesson-08/agent-1/retrieval.py` (L173-L181):**

## Step 9 — Late chunking: contextualize inside the embedder

Different angle entirely. Contextual retrieval pays an LLM. Parent-doc indexes twice. Late chunking does neither — it pushes the contextualization down into the embedder itself.

Here is the mental model. A normal embedder reads a chunk's tokens, produces one vector per token, then mean-pools them into one chunk vector. The token vectors only "see" their fellow tokens in the same chunk — anything in the rest of the document is invisible.

Long-context embedders like Jina v3 (8K token context) can read multiple chunks at once. The token-level attention has the whole document available; every token vector picks up signal from every other token vector in the input. Late chunking exploits this: feed the chunks all together, run the long-context attention pass, **then** mean-pool per chunk. Each chunk's output vector knows about every other chunk it was sent with.

The API surface is one extra parameter — `late_chunking=true` on Jina v3's embeddings endpoint. We pass our own pre-split chunks; Jina embeds them with full-input attention and returns one vector per chunk in the same order.

The paper that defines this: arXiv 2409.04701 — *"Late Chunking: Contextual Chunk Embeddings Using Long-Context Embedding Models."* Worth reading once if you build with this technique in production.

**Gloss**

- **mean-pool** — *to average together,* a "pool" being a body of values you are combining. *Here*: averaging the per-token vectors into one chunk-level vector. "Mean" specifies arithmetic average (vs. max-pool, sum-pool).
- **attention** (transformer-jargon) — *the mechanism inside a transformer that lets each token "look at" every other token in the input.* *Here*: long-context attention can see across chunk boundaries because the whole document is in one input.
- **push down** (idiomatic) — *move responsibility to a lower layer.* *Here*: instead of solving anaphora with an LLM call (high in the stack), late chunking solves it inside the embedder itself (low in the stack) — closer to the model, no extra orchestration.

---

**Anchored on `lesson-08/agent-1/chunking_v2.py` (L397-L434):**

## Step 10 — Late chunking: the indexing call

Look at `_build_late_chunks`. For each document we recursive-chunk into the same pieces naive would produce, then call `embed_passages_late_chunking(pieces)` with the list of chunks. One Jina v3 call per doc, the response is one vector per chunk.

The order matters. Returned vector `i` is the embedding of `pieces[i]`, computed in the context of all the other pieces in the same call. We zip them back together by position.

What made this lesson easier than it sounds: there is no special chunk format. You hand Jina the same recursively-split text you would embed normally; the only difference is the `late_chunking=true` flag in the request body.

What is worth flagging: late chunking is **bounded by the embedder's context window**. Jina v3 maxes at 8K tokens. A document over that limit gets split into 8K-token windows and late-chunked within each window — chunks across window boundaries do not see each other. None of our cooking docs hit that limit, but production data (technical manuals, contracts, books) routinely will.

The `was_late_chunked: true` metadata flag is a convenience marker so debugging tools can tell at a glance which collection a vector came from. It does not affect retrieval.

**Gloss**

- **window** (technical idiom) — *the maximum amount of input a model can process at once,* like a window that can only show so much of a scene at a time. *Here*: Jina v3's 8K context window is the cap on how much text fits in one late-chunking call.
- **bound** (verb, idiomatic) — *to be limited or constrained by.* *Here*: a system "bounded by" something has that thing as its upper or lower limit.
- **convenience** (adjective use) — *something that makes things easier rather than something necessary.* *Here*: the `was_late_chunked` flag is purely for debugging convenience; the system would work without it.

---

**Anchored on `lesson-08/agent-1/eval.py` (L200-L234):**

## Step 11 — Eval design: same queries, four strategies

Two eval sets, four strategies, one comparison table. The harness in `eval.py` builds all four indexes once at startup (idempotent — re-running is free), then runs every query against every strategy and prints both an aggregate table and a per-question recovery view.

**Eval sets:**

- `eval_anaphora.json` — 7 queries on the technique articles. Each query targets a paragraph that uses anaphora and never names the topic in the chunk. *"At what temperature does the Maillard reaction kick in?"* hits a chunk whose only temperature mention is "this browning kicks in past about 280F."
- `lesson-07/agent-1/eval_hard.json` — the 6 hard queries from lesson 7 (paraphrase, multi-recipe, negation, cross-cutting). We reuse them so the strategies get tested on a familiar baseline.

**Metrics:**

- `doc_hit@5` — did the expected document appear among the top-5 hits?
- `MRR` — Mean Reciprocal Rank: 1/rank of the first correct hit. Punishes burying the right answer below rank 1.
- `chunk_hit@5` — did any retrieved chunk's text contain the expected keyword? Catches the "right doc, wrong chunk" case.
- `mean_latency_ms` — wall clock per query, post-index-build.

Writing two metrics that disagree on purpose is the whole point. A strategy that lifts `doc_hit@5` but drops `MRR` is finding the right doc but burying it. That is a weaker form of "winning" than lifting both.

**Gloss**

- **harness** — *literally the leather straps that attach a horse to a cart.* In software, the test harness is the supporting code that sets up and runs your tests. *Here*: the loop that wires inputs (queries) into each strategy and collects outputs (metrics).
- **baseline** — *the line at the bottom of a graph from which everything is measured up.* *Here*: the reference point — the same eval set we measured lessons 4-7 against.
- **on purpose** (idiomatic) — *deliberately, by design.* *Here*: we picked metrics that disagree because each one catches a different failure mode.

---

**Anchored on `lesson-08/agent-1/eval_output.json` (L1-L5):**

## Step 12 — The numbers, and the honest answer

Here is what our eval actually produced. Two tables; read both.

**Anaphora set (technique articles, 7 queries):**
```
strategy        doc_hit@5    MRR     chunk_hit@5    avg_lat_ms
naive           1.000        1.000   1.000          660
contextual      1.000        1.000   0.857          590
parent          1.000        1.000   1.000          595
late            1.000        0.893   1.000          580
```

All four strategies hit doc_hit@5 = 1.000. Why? **There are only 4 technique documents.** Top-5 always returns all 4 docs. doc_hit@5 is degenerate on a 4-doc corpus — every strategy "wins" trivially. MRR is the only metric that discriminates here, and even it is mostly tied.

Late chunking has one MRR=0.250 case (cacio e pepe → emulsification.md, top-1 wrong). Contextual lost one chunk_hit (rescue-a-broken-sauce). Otherwise: a wash.

**Recipes set (lesson-07 hard set, 6 queries):**
```
strategy        doc_hit@5    MRR     chunk_hit@5    avg_lat_ms
naive           0.667        0.556   0.500          576
contextual      0.667        0.472   0.667          648
parent          0.833        0.483   0.833          692
late            0.333        0.208   0.500          509
```

Now the strategies actually disagree.

- **Parent-doc wins doc_hit@5 (0.833)** — bigger parent chunks contain more keyword hits, so multi-recipe queries like *"which dish takes the longest start-to-finish?"* find the right parent containing the *3 hours* mention.
- **Naive wins MRR (0.556)** — on a small, simple, self-contained corpus, fancy strategies do not pay for their overhead.
- **Late chunking REGRESSES BADLY** — MRR 0.208 vs naive 0.556. Late chunking pulls the chunk vector toward the document's overall theme; on recipes (each doc is one tightly-themed unit) that *muddies* per-chunk specificity rather than helping.
- **Contextual is neutral-to-slightly-worse than naive** — 0.472 vs 0.556 MRR. The blurb adds noise on a corpus where each chunk already contains the topic word.

Anthropic's blog reports 35% / 49% / 67% reduction in retrieval failure rate with contextual / +BM25 / +rerank, **on their corpus** (codebases, technical docs, Wikipedia). Our corpus is different; we get a different shape. **That is the eval working correctly.**

**Gloss**

- **degenerate** (technical idiom) — *normally means "morally fallen," but in math/CS it means "a special case where the structure collapses."* *Here*: when a metric becomes trivial because the test conditions cannot exercise it (4 docs in top-5 always returns all 4).
- **regress** (verb) — *to go backwards.* *Here*: software-test usage — a regression is when something that used to work breaks after a change. A strategy "regresses" the metric when its score is worse than baseline.
- **wash** (idiomatic) — *a tie; no winner, no loser.* *Here*: roughly equal scores across all strategies.
- **muddy** (verb, idiomatic) — *to make unclear or impure,* like adding mud to clean water. *Here*: late chunking "muddies per-chunk specificity" = it averages every chunk toward the document mean, blurring chunk-to-chunk distinctions.

---

**Anchored on `lesson-08/agent-1/chunking_v2.py` (L1-L42):**

## Step 13 — Production matrix: when each strategy wins

The docstring at the top of `chunking_v2.py` summarizes the production matrix. Read it carefully — it is the entire lesson compressed into 8 lines.

The shape of your corpus, not your gut feeling, picks the chunking strategy.

- **Contextual** — best general-purpose default for **dense reference docs with anaphora** (codebases, contracts, technical manuals where pronouns and section-relative phrasing dominate). Worth its cost when chunks would otherwise be unmoored from their topic. Anthropic's 35-67% failure-rate reduction is real on corpora that match this profile.

- **Parent-doc** — best for **hierarchical text where the answer needs surrounding context to make sense.** Books with chapters, legal text where one clause references "the foregoing definitions," technical specs that bury "see step 4 above" everywhere. Also a strong fit when retrieval needs to be precise but generation needs more context.

- **Late chunking** — best for **small-to-medium docs that fit Jina v3's 8K context window AND have heavy cross-paragraph dependencies.** Technical/legal text where context-loss is fatal. Surprisingly: *not* a good fit for short self-contained docs (recipes, FAQ items) — the cross-chunk averaging hurts more than it helps.

- **Naive** — the right default for **tiny self-contained chunks** (FAQ Q&A pairs, support ticket bodies, product cards), simple corpora, and prototypes. The cost-benefit of upgrading kicks in only once your chunks genuinely lose information at chunk boundaries.

The meta-rule, the one you take with you forever: **measure first, upgrade chunking second.** Build the eval before you switch strategies. If the failure modes you see are not anaphora or context-loss, contextual / parent / late will not fix them — they will just add cost and latency to a problem they were not designed for.

This matches the playbook lesson 7 left you with: chunking → query understanding → hybrid → rerank, *in that order*. But within "chunking" there is no single right answer — there are four strategies and a corpus-shape decision tree.

**Gloss**

- **unmoored** — *a moored boat is one tied to a dock; an unmoored boat has come loose and drifts.* *Here*: a chunk "unmoored from its topic" has no anchor word identifying what it is about; it drifts in the embedding space.
- **gut feeling** — *intuition; a sense of what feels right without conscious reasoning.* *Here*: the explicit contrast — pick the strategy from corpus shape, NOT from a hunch about which one sounds fanciest.
- **fatal** (idiomatic) — *deadly; causing complete failure.* *Here*: "context-loss is fatal" = if a legal/medical answer comes back without its surrounding context, it can be dangerously wrong.
- **decision tree** — *a flowchart-style decision aid where each branch leads to another question.* *Here*: a structured way to pick a strategy by answering questions about your corpus shape.

---

**Anchored on `lesson-08/agent-1/README.md` (L1-L8):**

## Step 14 — Summary & key takeaways

What you just built:

- **Four chunking strategies side by side** — naive, contextual, parent-doc, late chunking — each in its own Chroma collection so you can swap and compare.
- **Two eval sets** — one anaphora-heavy on technique articles (where naive *should* fail), one paraphrase/multi-doc on recipes (the lesson-7 hard set).
- **Honest numbers** — the eval reports what each strategy actually does on your corpus, not what marketing pages promise.

**Key terms to keep:**

- **Anaphora / antecedent** — the chunk-meaning failure mode where pronouns ("this", "that method") refer back to nouns the chunk no longer contains.
- **Contextual retrieval (Anthropic)** — LLM writes a 50-100 token "where this chunk sits" blurb, prepended before embed/BM25. Made affordable by prompt caching: ~$1 per million doc tokens at production scale.
- **Parent-doc retrieval** — small children for matching, large parents for generation. Two collections sharing a `parent_chunk_id` schema. Strong when the answer needs surrounding context.
- **Late chunking (Jina)** — `late_chunking=true` flag on Jina v3; embed the whole doc with long-context attention, mean-pool per chunk so each vector knows the whole. Bounded by 8K context window.
- **Prompt caching** — cache-write at 1.25× input price, cache-read at 0.10× — 90% discount on the cached prefix. The economic engine behind contextual retrieval.

**The big takeaway:**

> *Chunking strategy is a function of corpus shape, not a fashion choice.*

Measure failure modes before you upgrade. If your corpus does not have anaphora, contextual will not help. If your docs are short and self-contained, late chunking can actively regress. If your eval cannot tell strategies apart (like our 4-doc anaphora set with doc_hit@5), it is the eval that needs more queries — adding more strategies will not surface a winner that does not exist.

Next lesson takes us into **eval-driven development with RAGAS** + **listwise LLM reranking**. We have built every retrieval and chunking primitive in the playbook; lesson 9 is about *how to know any of it works*.

**Gloss**

- **fashion choice** (idiomatic) — *something picked for style or trend rather than fit-for-purpose,* like buying a coat because it looks cool not because it keeps you warm. *Here*: the contrast — chunking should be picked from corpus shape, not from "contextual is the new hotness."
- **economic engine** — *the underlying driver of cost economics for a system,* by analogy with a car engine driving the wheels. *Here*: prompt caching is what makes contextual retrieval economically viable — without it, the technique is too expensive to scale.
- **primitive** (jargon) — *a basic building block — primitive in the sense of "fundamental,"* not "crude." *Here*: chunkers, embedders, retrievers, fusers, rerankers, query rewriters — the elemental pieces a RAG system is composed from.
