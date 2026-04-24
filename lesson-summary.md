# RAG Learning Track — Course Summary (Lessons 1-5)

Five lessons that take you from "what is an embedding" to a production-shaped hybrid-retrieval RAG loop with grounded, cited, abstaining answers — measured by a scorecard, not a vibe.

## How to use this file

This is the cross-lesson review artifact. When you come back to this track after a gap — a week, a month, six months — open this file first. It exists to reload the whole arc into your head in one scroll, surface the load-bearing ideas that recur across lessons, and remind you which decisions were made and why.

It is NOT a replacement for the per-lesson materials. The depth lives in `lesson-0X/lesson.md` (guided tour) and `lesson-0X/learnings.md` (the richest source — live Q&A, comprehension checks, and quiz-grade digressions where most of the real teaching happened). This file is the index and the narrative; those are the pages.

Read the per-lesson sections to remember what each lesson built. Read the cross-lesson themes to remember what ideas span them. Read the consolidated glossary when a term has gone fuzzy. Read the production checklist when you start a new RAG project.

---

## Lesson 1 — Embeddings: Teaching Machines to Compare Meaning

**What it taught.** Turn any piece of text into a fixed-size vector of floats that encodes meaning, then compare two vectors with cosine similarity to find what is "close." Everything in later lessons sits on top of this primitive. The demo was 8 movie plots plus the query "a heist in space" — no plot matches both words literally, but embeddings rank Ocean's Eleven, Inception, and The Martian at the top because their meaning-map positions cluster around the query's pin.

This is also where the mechanical pieces clicked: tokenization splits text into sub-word pieces, each token gets a hidden vector via a transformer, and those are pooled (usually averaged) into one fixed-size embedding. The *length matters* insight emerges right here — the more tokens you average, the more each individual meaning dilutes. That is the entire seed of the chunking problem in Lesson 3.

### Core techniques learned

- The Jina HTTP call — a single `requests.post` to `/v1/embeddings` with `{"model", "input", "dimensions"}` and a Bearer auth header. The whole "client library" is a four-line function.
- `cosine_sim(a, b) = dot(a, b) / (norm(a) * norm(b))` — pair-wise multiply and sum, divided by the lengths. Output in `[-1, 1]`: 1 is same direction, 0 is unrelated, -1 is opposite.
- Matryoshka truncation — ask the API for `dimensions=512` (or 256, or 64). The first K dimensions of a Matryoshka-trained 1024-dim vector are a complete, usable K-dim embedding. Storage shrinks linearly; top-k quality drops far less than linearly.
- Batching — one request with N inputs, not N requests. Network overhead dominates; batching is a 10-100x speedup.
- Vectorized ranking — `scores = corpus @ query` is one matrix-vector multiply equivalent to thousands of dot products. Naive `for chunk in chunks: cosine_sim(...)` is the slow shape; matrix math is the production shape.

### Memorable insight from the QA

> "Embeddings are fingerprints, not summaries."

Salman initially thought the embedding was a "compressed summary" of the text. The clarification: a summary is shorter readable English; an embedding is a numeric fingerprint that captures *what this text is about*, not the text itself. You cannot reconstruct the original from it. It is only useful when compared to other embeddings from the same model.

The other big QA moment was the **parametric-memory experiment**. Salman ran the script with `QUERY = "The Martian"` (just the name, no description) and confirmed empirically that the Mars-survival plot won at 0.724 with a 0.166 gap to the runner-up — the query and plot share zero words. The same experiment also exposed the **anchor-words-can-hurt** effect: stripping `"Ocean's Eleven"` from a plot raised its score against the Martian query (0.461 -> 0.478), because the name pulled the embedding toward the casino/heist neighborhood, away from the space/survival neighborhood.

### Key technical terms introduced

- **Embedding** — a fixed-size vector of floats representing the meaning of a piece of text.
- **Cosine similarity** — angle-based similarity in `[-1, 1]`, length-invariant by construction.
- **Dot product** — pair-wise multiply and sum; one number out, regardless of vector length.
- **Norm** — vector length; Pythagoras generalized to N dimensions.
- **Token / tokenization** — splitting text into model-readable pieces (~3/4 of a word in English).
- **Mean pooling** — averaging per-token vectors into one final embedding. Source of dilution.
- **Matryoshka truncation** — first-K of a 1024-dim vector is a working K-dim vector when the model is trained for it.
- **Parametric memory** — the world knowledge baked into the model from its training data.
- **Batching** — sending N texts in one API call instead of N calls.
- **Corpus** — Latin for "body" (of text); the collection of documents you are searching over.

### How it connects to the other lessons

Lesson 1 is the bedrock. Lesson 2 takes its `text -> vector` primitive and puts persistence, metadata, and a real search index around it. Lesson 3 takes the *length matters* insight and makes it concrete — chunking exists because mean pooling dilutes long inputs. Lesson 4 reuses the same Jina call but adds the asymmetric task prefix (`retrieval.passage` at ingest, `retrieval.query` at query time) that Lesson 1 skipped, and parametric memory returns as the *reason RAG needs the grounding + abstention instructions* — it is what the model falls back on when you do not tell it not to. Lesson 5 names what dense embeddings fail at: rare tokens, because sub-word tokenization shreds them and mean pooling averages them away.

---

## Lesson 2 — Your First Vector Store: Chroma and Persistent Retrieval

**What it taught.** A Python list is a toy. Once you have more than a few thousand vectors and care about persistence, concurrency, or sub-100ms latency, you graduate to a vector database. Chroma is the friendliest entry point — a SQLite-plus-HNSW package that runs in-process with no server. The demo was 30 animal paragraphs tagged with `category` (mammal/bird/reptile/insect/fish) and `habitat` (land/water/air), enough variety to make filters actually bite.

The bigger lesson is architectural: **embed once, query forever**. Ingestion is slow, batch, and rare (seconds, once per document lifetime). Retrieval is fast, streaming, and frequent (milliseconds, millions of times). Every production RAG design hangs on that asymmetry. You also pick up the distance-vs-similarity flip (Chroma returns `distance = 1 - cosine_sim` because nearest-neighbor indexes minimize, not maximize) and the single most important production truth of this lesson: **metadata filtering is the RAG superpower**. Semantic similarity alone is a demo; filtered semantic similarity is a product.

### Core techniques learned

- `PersistentClient(path="./chroma_data")` — survives restarts. Two other flavors exist (`Client`, `HttpClient`) with the same API.
- `get_or_create_collection("name", metadata={"hnsw:space": "cosine"})` — idempotent; the distance metric is baked into the HNSW graph at creation time and cannot be changed without rebuilding.
- **Bring-your-own-embeddings (BYOE)** — you compute vectors externally and hand them to Chroma via `embeddings=[...]` in `add()`. Three wins: control, separation of concerns, portability across vector DBs.
- **Parallel-list `add()`** — `ids`, `documents`, `embeddings`, `metadatas` are four lists of equal length, in the same order. Not a list of dicts.
- **Idempotent ingestion guard** — `if collection.count() == 0` skips re-embedding on every run. Re-running the script loads from disk; delete `chroma_data/` to start over.
- **`where` filters** — the full MongoDB-style operator vocabulary: `$eq`, `$ne`, `$in`, `$nin`, `$and`, `$or`, `$not`, `$gt`/`$lt`, `$contains`. Applied *before* the vector search, so filters narrow the pool HNSW then searches inside.

### Memorable insight from the QA

> "Metadata schemas define the ontology your RAG system operates under."

The principle is **orthogonal axes**. Separate `category` from `habitat` from `audience` from `product_tier`; never bake combinations into a single field like `"enterprise_billing_article"`. With orthogonal axes every combination is queryable: `{mammal, air}` gives you bats; `{bird, water}` gives you penguins; `{category: "billing", audience: "enterprise", product_tier: "pro"}` gives you a real access-controlled slice. With a conflated field you cannot answer "all billing articles across audiences" without string surgery.

The other sharp Q&A moment was on `hnsw:space`: the metric is not a "search setting" — it **is** the index. Cosine-built edges connect vectors with similar *direction*; L2-built edges connect vectors close in *direction AND magnitude*. Same raw vectors, completely different graph topology. Change the metric post-creation and the walker makes wrong decisions. The only migration path is full re-ingest.

### Key technical terms introduced

- **Vector database** — a system that stores vectors + payload and serves nearest-neighbor queries in sub-linear time.
- **Chroma** — Greek for "color" / marker; the open-source vector DB used throughout the track.
- **HNSW** — Hierarchical Navigable Small World; graph-based approximate nearest-neighbor index, default in nearly every production vector DB.
- **Persistent vs in-memory** — data that outlives the process (`PersistentClient`) vs data that dies with it (`Client`).
- **Collection** — Chroma's word for "a table of vectors + documents + metadata with one schema and one distance metric."
- **Metadata** — literally "data about data." Structured facts attached to each vector (scalars only in Chroma — strings, numbers, booleans).
- **Distance metric** — cosine / L2 / inner product. Cosine is the safe default for normalized text embeddings.
- **Cosine distance** — `1 - cosine_similarity`. Chroma returns distance; flip at the presentation layer.
- **Idempotent** — the same no matter how many times you do it.
- **Orthogonal axes** — independent metadata dimensions that combine freely.
- **Semantic anchor** — a specific, distinctive word or fact in a chunk that pins its embedding to a unique region of the meaning-map.

### How it connects to the other lessons

Lesson 2 takes Lesson 1's `text -> vector` primitive and wraps it in persistence, filters, and a proper nearest-neighbor index. Lesson 3's chunks feed into Lesson 2's `collection.add()`. Lesson 4 reuses the same Chroma setup as the retrieval layer of the full RAG loop, where the metadata fields designed here (source, doc_id, chunk_index, char_range) finally pay off as citation material. Lesson 5 keeps Chroma as the dense-retrieval half of the hybrid pipeline and runs a separate BM25 index alongside.

---

## Lesson 3 — Chunking That Doesn't Destroy Meaning

**What it taught.** Real documents are long. You cannot embed a 10,000-word essay as one vector because (1) the model has a window limit and (2) mean pooling smears everything into generic mush — the dilution problem from Lesson 1 applied. The fix is chunking: slice the document into pieces small enough that each piece is still *about something*, embed each separately, retrieve the relevant ones at query time.

The demo chunked Paul Graham's *Cities and Ambition* (~3,000 words) three ways — **fixed-size** (every 500 chars, caveman splitter), **recursive with overlap** (the production default), and **semantic** (embed every sentence, cut on topic shifts) — and compared their top-3 for the query *"what makes a city ambitious."* Then came the 2026 punchline: on real benchmarks (Vecta Feb 2026, Vectara NAACL 2025), recursive 512-token beats semantic chunking by ~15 points. The clever algorithm loses to the boring one.

### Core techniques learned

- **Chunk as a typed record** — `namedtuple("Chunk", ["text", "strategy", "position", "char_range", "source", "parent_doc_id"])`. Every chunk carries its provenance so citations are renderable and debugging is possible.
- **Fixed-size chunking** — walk the text N chars at a time. Dumb baseline. Fine for log lines, sensor data, chat turns; disaster for prose.
- **Recursive character chunking with overlap** — try `\n\n` first, fall back to `\n`, then `". "`, then `" "`, then `""`. Greedy-merge back up to `size`. Prepend the last `overlap` chars of the previous *raw* chunk (not of the overlap-augmented chunk — that way overlap does not compound).
- **Semantic chunking** — split to sentences, embed each, compute cosine distance between consecutive sentences, find the Pth percentile of those distances, cut wherever a gap exceeds it. Percentile adapts to each document's own distribution.
- **Overlap tuning** — 10-20% is the sweet spot. Too little loses boundary context; too much causes dilution, duplicate retrieval, and score compression (a U-curve, not monotonic).
- **Structure-aware tuning** — prepend doc title + section heading to each chunk before embedding ("metadata augmentation"). Often 5-10% recall@5 for free.

### Memorable insight from the QA

> "Clever is not the same as useful."

Semantic chunking *sounds* like it should win — it adapts to the document, cuts on topic shifts, is the most sophisticated option on the shelf. On Salman's actual run of PG's essay, it produced chunks ranging from 55 to 3,939 chars — both failure modes at once. The 55-char chunk scored the highest cosine similarity in the whole run (0.853) because it was tightly about one thing, but it was basically a section header with nothing for an LLM to answer with. The 3,939-char chunk suffered the Lesson 1 mean-pooling dilution. Recursive's 181-564 char range had neither problem and produced three coherent top-3 hits that an LLM could actually use.

The deep mechanism: semantic chunking has no hard size cap. Fixed and recursive cap at 500. Semantic only cuts on relatively-big inter-sentence distances. Uniformly-flowing documents produce giant chunks no matter how low you set the percentile; rapidly-drifting documents produce 40-80 token fragments that starve the LLM for context. Recursive sidesteps both ends with one design choice — hard cap + overlap — and that consistency beats adaptivity on real benchmarks.

### Key technical terms introduced

- **Chunk** — one piece of a document embedded and indexed as a unit.
- **Chunk size** — chars or tokens per chunk (500c / 512t is the 2026 default for prose).
- **Overlap** — N chars shared between consecutive chunks. Prevents boundary amnesia. 10-20% sweet spot.
- **Separator hierarchy** — ordered list of splitters (paragraph -> line -> sentence -> word -> character), best-first.
- **Recursive chunking** — apply the hierarchy; if a sub-piece is still too big, recurse with the finer half of the separator list.
- **Greedy merge** — after splitting, re-pack small pieces up to `size` so chunks are not unnecessarily fragmentary.
- **Semantic chunking** — cut on cosine-distance spikes between consecutive sentences.
- **Percentile breakpoint** — the cutoff distance in semantic chunking; top 10% of gaps by default.
- **Semantic dilution** — quality loss when embedding text that is too long for one vector to represent.
- **Provenance** — the metadata chain (source, position, char_range, parent_doc_id) that lets you trace an answer back to its source chunks.
- **Citation** — the rendered output of provenance — "[Source: billing.md, paragraph 5]".
- **Graceful degradation** — quality drops smoothly, not off a cliff (applied to Matryoshka; related to recursive's design).
- **Edge case** — a rare input that breaks the normal happy path.
- **NLTK / spaCy / syntok / pysbd** — production-grade sentence splitters; we use a regex for teaching.

### How it connects to the other lessons

Lesson 3 turns Lesson 1's dilution observation into a concrete engineering practice. The chunks it produces are what Lesson 4 feeds into Chroma (via the ingest path inherited from Lesson 2) and what Lesson 5 tokenizes into the BM25 index. Every future retrieval quality conversation in the track traces back to chunking as the foundation: re-rankers can only reorder what chunking produced, and hybrid only extends coverage — neither can rescue a pipeline whose chunks are wrong.

---

## Lesson 4 — Retrieval + Generation: Your First RAG Loop

**What it taught.** This is the lesson where Lessons 1-3 become a product. The glue is a 9-line `answer()` function that collapses to four stages: **retrieve** top-k chunks from Chroma, **build_prompt** (sandwich rules + numbered context + question + reminder), **generate** with a low-temperature LLM, **render** parsed `[n]` citation markers. Demo'd on a fake SaaS called Nimbus (six markdown docs: pricing, AI-search, integrations, data export, getting-started, troubleshooting) with three prompts — a normal question, a rare-token error code lookup (NMB-4012), and an unanswerable one (offline handwriting recognition).

The two new skill areas are **prompt engineering** (the sandwich defense, grounding, abstention, citations-by-number) and **retrieval evaluation** (recall@k, precision@k, MRR, chunk_hit, and the 10-question golden set). The lesson closes with the tuning playbook — chunking first, rerank second, hybrid third, never swap embeddings first — which becomes the spine of Lesson 5.

### Core techniques learned

- **Asymmetric embeddings** — `task="retrieval.passage"` at ingest, `task="retrieval.query"` at query time. Jina v3, Cohere v3, Voyage v3 require this; OpenAI does not. Wrong task = 5-15% recall drop, silent.
- **The prompt sandwich** — rules at the top of the system prompt AND a brief reminder at the bottom of the user prompt. Defends against lost-in-the-middle / U-shape attention.
- **Grounding instruction** — "Answer ONLY from context" (positive: defines WHERE to pull from).
- **Abstention instruction** — "If the context does not contain the answer, reply with exactly: I don't know based on the provided context." (negative: defines the FALLBACK). Without this single line, the model hallucinates from parametric memory.
- **Citation markers** — `[1]`, `[2]` after every claim, mapped back via a `\[(\d+)\]` regex to the retrieved chunks.
- **Temperature 0.1** — low for factual / grounded / citing tasks; high (0.7+) for creative work. Temperature is a sampling-randomness dial, not an intelligence dial.
- **Golden dataset** — 10 hand-labeled `(question, expected_doc_ids)` pairs with difficulty tiers (easy / medium / hard / unanswerable).
- **recall@k** — fraction of expected docs that appear in top-k.
- **precision@k** — fraction of returned docs that are relevant.
- **MRR** — 1/rank of the first relevant doc, averaged across queries.
- **chunk_hit** — did a specific expected keyword appear in any retrieved chunk's text (stricter than doc-level).
- **The tuning playbook** — chunking first (cheapest, biggest lever) -> rerank second (cross-encoder on top-20 from bi-encoder) -> hybrid third -> NEVER swap embeddings first.

### Memorable insight from the QA

> "Evaluation isn't a vibe, it's a scorecard."

And its shadow, quoted just as often:

> "A RAG system that never says 'I don't know' is hallucinating by default."

The eval lesson arrived through a planted surprise. Salman's first run of `eval.py` on the original 10-question set returned `recall@5 = 1.000` across all scored questions. Looks great — until you realize a scorecard that always says 1.0 is a broken scorecard: you cannot detect regressions. Change `chunk_size` from 500 to 2000 tomorrow and retrieval genuinely degrades, but recall@5 stays at 1.0 because the right doc is still in a tiny 6-doc corpus. You ship the regression blind.

The fix was to rewrite the eval set from scratch into 12 harder questions — multi-recipe (forces wider retrieval), heavy paraphrase (no lexical overlap with source), distractor-prone (the word "egg" bait-and-switch), and chunk-specific (`expected_keyword` that must appear in some retrieved chunk's text). Recall dropped to 0.955, precision settled at 0.709, MRR at 0.773, chunk_hit at 0.857 — now the scorecard had room to move. Three real failures surfaced: the "serves four" multi-recipe miss, the raw-egg distractor ranking, and the noodle-soup paraphrase that pulled lasagna to rank 1. Those three failures became the stress test Lesson 5 would try to fix.

The other memorable line — "the LLM is a commodity; your retrieval is your moat" — explains why the tuning playbook starts at chunking and ends at embeddings. LLMs are a 5-line diff to swap. Your chunking strategy + your embedding choices + your metadata schema + your golden set are years of domain knowledge that a competitor cannot copy.

### Key technical terms introduced

- **RAG loop** — retrieve -> build_prompt -> generate -> render. The 9-line canonical shape.
- **Grounding** — tying the model's answer to retrieved passages, not training data.
- **Hallucination** — fluent, confident, wrong output not supported by context.
- **Abstention** — refusing to answer when context does not support one. Correct refusals are a feature, not a failure.
- **Parametric memory** — world knowledge baked into the model's weights.
- **Sandwich defense** — rules at the top AND a reminder at the bottom, to survive lost-in-the-middle attention.
- **Lost-in-the-middle / U-shape attention** — LLMs pay most attention to the start and end of a prompt, least to the middle (Liu et al. 2023).
- **Token budget** — the finite tokens-per-call you spend on instructions + context + output.
- **Commodity (vs moat)** — the LLM is commodity (swappable); retrieval is moat (hard to copy).
- **Table-stakes** — the minimum feature required to be taken seriously. Citations are table-stakes.
- **Golden dataset** — a hand-labeled ground-truth set for measuring retrieval.
- **recall@k / precision@k / MRR / chunk_hit@k** — the minimum viable scorecard.
- **F1@k** — harmonic mean of precision and recall; punishes the weaker of the two.
- **HNSW internals** — layers assigned randomly, vectors immutable, neighbors bidirectional, graph topology ~= the metric.
- **BM25** — Best Matching 25 (Okapi project, TREC-3 1994). Classic lexical scoring with IDF, TF saturation, length normalization.
- **Cross-encoder (reranker)** — reads query + doc together, outputs one relevance score. Slow but accurate. Use on top-20 from a bi-encoder.
- **Bi-encoder** — encodes query and doc independently (what an embedding model is). Fast, coarse.
- **Re-ranker examples** — Cohere Rerank 3.5, Jina Reranker v3, Voyage Rerank 2, bge-reranker-v3.
- **Subword tokenization** — splitting words into BPE/WordPiece fragments. Why rare tokens like APG-165 fail under dense retrieval.

### How it connects to the other lessons

Lesson 4 is where Lessons 1-3 finally combine into a shippable product. Its three pieces connect backward into each of them: Jina v3 from Lesson 1 gains the asymmetric task flag; Chroma from Lesson 2 gains the full retrieve-cite-debug loop and a richer metadata schema; recursive 500/80 chunking from Lesson 3 becomes the production default that quietly out-performs fancier alternatives. And it sets up Lesson 5 explicitly: the tuning playbook sequenced hybrid last, the NMB-4012 / rare-token case was flagged as the canonical hybrid win, and the three hard-eval failures (multi-recipe, raw-egg, noodle-soup) became the empirical test bench Lesson 5 used to verify whether hybrid actually helps.

---

## Lesson 5 — Hybrid Retrieval: BM25, Dense Vectors, and RRF Fusion

**What it taught.** Dense retrieval has a blind spot: rare tokens. Error codes (`ERR_4021`), SKUs (`ATLAS-7700`), acronyms, version strings get shredded by sub-word tokenization into fragments like `ER`, `R`, `_`, `40`, `21`, and then averaged into nothing by mean pooling. Lexical retrieval is the opposite philosophy — BM25 matches exact words with zero understanding of meaning, and it crushes exactly the queries dense fails on. The two approaches fail in **orthogonal** ways, which means fusing them works.

The demo was 20 hand-crafted support tickets and three queries chosen to walk through each failure mode. **"ERR_4021 keeps crashing"** — BM25 wins; dense drops a real ERR_4021 ticket to rank 5 because its prose is about PDFs rather than crashes. **"my app won't start after update"** — dense wins; BM25 ranks a dark-mode ticket #2 because it contains the word "starts," lexically close and semantically opposite. **"ATLAS-7700 freezing on cold boot"** — hybrid wins; neither retriever is confident alone, but the right ticket is in the top-2 of both, and RRF promotes what both retrievers agree on.

The fusion algorithm — **Reciprocal Rank Fusion** — is four lines of real logic. For every document in any ranked list, compute `1 / (k + rank)`, sum across lists, sort by the sum. The mic drop: RRF ignores scores entirely. Dense returns `[0, 1]` cosine similarities, BM25 returns unbounded numbers like 6.9 — you cannot average them. RRF sidesteps the whole calibration problem by using only rank positions, which are automatically on the same scale.

### Core techniques learned

- **BM25Okapi** via the `rank_bm25` library — whitespace + punctuation tokenizer, `k1 = 1.5` saturation, `b = 0.75` length normalization, corpus-wide IDF. `get_scores(tokens)` returns one score per document.
- **Sparse vs dense, in storage** — sparse vectors have `|vocabulary|` slots, mostly zero; stored as an inverted index (`word -> [(doc_id, weight), ...]`) that never materializes the zeros. Dense vectors have 1024 slots, all nonzero.
- **Asymmetric failure modes** — dense misses rare tokens; BM25 misses paraphrase. Orthogonal means they rarely fail together.
- **Reciprocal Rank Fusion** — `1 / (k + rank)` summed across retrievers. k=60 is the paper default (for top-100 fusion); we used k=20 because we only fuse top-5 ranks and want more rank differentiation.
- **The agreement dial** — small `k` sharpens rank gaps so a single strong top-1 dominates; large `k` flattens rank gaps so agreement across retrievers dominates.
- **Over-fetching** — fetch `top_k * 3` from each retriever before fusing, then truncate to `top_k` after fusion. Lets RRF see winners that are deeper in one retriever's list but high in the other.
- **Query routing** — classify each query at runtime (identifier-like tokens -> hybrid; pure natural language -> dense-only). Notion, Linear, Zendesk do this in production.
- **The production default in 2026** — every mainstream vector DB (Qdrant, Elasticsearch, Weaviate, OpenSearch, Milvus, Vespa) ships hybrid + RRF out of the box. Rolling your own is for learning; in production you flip a flag.

### Memorable insight from the QA

> "Dense finds meaning. BM25 finds exactness. RRF lets you have both without having to pick."

And the one that caught the footgun:

> "Hybrid is not a free win."

The challenge run proved both lines empirically. Aggregate MRR went from 0.773 (dense) to 0.909 (hybrid) across the 12-question eval. The noodle-soup failure from Lesson 4 got fixed cleanly — "soup" turned out to be the decisive lexical signal because inside the 5-recipe corpus only miso-ramen is a soup, giving the word huge corpus-local IDF even though it is a common English word. The raw-egg distractor got fixed too. But the "serves four" multi-recipe query went from dense recall=0.50 to hybrid recall=0.00 — the fused top-5 returned `[miso-ramen, lasagna, miso-ramen, lasagna, lasagna]`, neither expected recipe present. Live RRF dilution: dense's wrong picks plus BM25's wrong picks crowded out the correct answers when neither retriever had them in their top-5.

Over-fetching 3x fixed it: fetching top-15 from each, fusing, then truncating to top-5 pulled the correct docs into the candidate pool. New hybrid recall went to 1.000, MRR to 1.000, precision to 0.727. The refined mental model: hybrid has two distinct failure modes. **Corpus-type failure** (pure-prose corpora where BM25 contributes noise — no amount of over-fetch rescues that; always A/B test on your data). **Under-fetching failure** (even on favorable corpora, docs that are deep in one retriever's list and shallow in the other never reach the fuser — fix with 3x-10x over-fetch, a no-brainer default).

The other quietly-powerful insight came from Q8 of the QA: if RRF only sees ranks, why tune BM25's `k1` and `b`? Because **ranks come from scores**. RRF throws scores away during fusion, but the scores determined the ranks before fusion. Tune k1 differently and a different document lands at BM25 rank 1. Upstream choices propagate — GIGO applies even across algorithm boundaries.

### Key technical terms introduced

- **Hybrid retrieval** — running multiple retrievers in parallel and fusing their rankings.
- **Lexical retrieval** — matching on exact word strings (BM25, TF-IDF). "Lexical" from Greek *lexis*, "about words."
- **Sparse vector** — most positions zero; one position per vocabulary word.
- **Dense vector** — every position nonzero; fixed size (1024 for Jina v3).
- **Fusion** — combining multiple ranked lists into one.
- **Reciprocal** — flipped: 1/x.
- **RRF (Reciprocal Rank Fusion)** — the canonical 4-line fusion algorithm; k=60 paper default.
- **Inverted index** — word -> list of (doc_id, weight). The real storage behind sparse retrieval.
- **CSR / sparse matrix** — Compressed Sparse Row; the storage format for sparse numerical data.
- **IDF (inverse document frequency)** — rare-word weighting; the rarer the word, the bigger the IDF.
- **TF (term frequency)** — how often a term appears in a document.
- **Length normalization** — the `b` knob; penalizes long docs so they do not win by volume.
- **Saturation** — `k1` controls how fast repeat occurrences stop adding score. Asymptote at `k1 + 1`.
- **Hit density** — hits per unit of document length. BM25 rewards density, not raw hit count.
- **BM25 "25"** — the 25th variant in the Okapi probabilistic-retrieval series (TREC-3, 1994).
- **TREC** — Text REtrieval Conference, NIST since 1992. Where BM25 got its defaults.
- **Smoothing constant** — a value added to a formula to dampen sharp changes; `k` in RRF.
- **Scale-free** — a quantity whose meaning does not depend on units or range. Ranks are scale-free.
- **Orthogonal failure modes** — retrievers that fail on different kinds of queries; the precondition for fusion to help.
- **Over-fetching** — pulling more candidates per retriever than you ultimately return.
- **Query routing** — classifying queries at runtime and sending them to different retrievers.
- **CombSUM / CombMNZ / Learning-to-Rank** — alternative fusion schemes; use scores, need tuning, rarely beat RRF.
- **Footgun** — a tool that lets you shoot yourself in the foot. Hybrid on pure prose is a footgun.
- **Dilution** (ranking sense) — letting a noisy signal dampen a strong one. Specifically: RRF summing a wrong BM25 top-1 into the fused score.
- **GIGO** — garbage in, garbage out. Tuning upstream still matters even when downstream ignores the specific values.
- **Naming collision** — BM25's `k1`, RRF's `k`, and top-`k` are all called "k" and do different jobs.
- **Upstream / downstream** — river vocabulary for pipeline stages. Upstream choices propagate.
- **Acronym** — a short name pronounced as a word (NASA). Looks like noise to a dense embedder.

### How it connects to the other lessons

Lesson 5 picks up exactly where Lesson 4's tuning playbook left off: step 3 is hybrid, and the NMB-4012 case in Lesson 4's demo 2 was flagged as the canonical hybrid-win scenario. The dense retriever is Lesson 1 + Lesson 2 unchanged. The chunk size and overlap are Lesson 3's recursive 500/80 (though tickets happen to be chunk-sized so no chunking needed). The eval harness is Lesson 4's scorecard, extended to compare three retrievers side by side. The BM25 primer from Lesson 4's QA finally gets exercised. And the three hard-eval failures Lesson 4 left on the table — serves-four, raw-egg, noodle-soup — get revisited as the empirical stress test: two cleanly fixed, one made worse until over-fetching rescued it.

---

## Cross-lesson themes

The ideas that matter across multiple lessons — the ones to carry into every future RAG project.

### 1. Evaluation isn't a vibe, it's a scorecard

The phrase surfaces in Lesson 4 but the lesson arc validates it all the way through. Lesson 1's "change the query and re-run" eyeballing is fine for 8 movie plots. Lesson 2's filtered top-3 can be read by hand. Lesson 3 introduces the first real eval pressure — the Vecta and Vectara 2026 benchmarks that overturn the semantic-chunking prior. By Lesson 4 you have a golden set, recall@k, precision@k, MRR, and chunk_hit, and the lesson explicitly teaches that a scorecard always at 1.0 is a broken scorecard — you cannot detect regressions. Lesson 5 doubles down: aggregate MRR going up can hide a specific query type going from recall 0.50 to 0.00. **Always inspect per-query failures before shipping.** Measure before and after every change, or you are tuning blind.

### 2. The tuning playbook, in order: chunking -> rerank -> hybrid, never swap embeddings first

The spine of the second half of the track. Introduced in Lesson 4 and confirmed empirically in Lesson 5. The reasoning:

1. **Chunking first** — cheapest to iterate (~1 min per experiment, no new infrastructure), biggest lever (10-25 point recall@5 gains are routine), and it affects BOTH retrieval quality AND generation quality (the LLM reads chunk contents directly). Re-rankers can only reorder what chunking produced; they cannot rescue fragments or dilute-mush.
2. **Reranker second** — one extra API call, 100-300ms latency, high-quality precision gains. Cross-encoder reads query + doc together, catching nuance the bi-encoder embedder missed.
3. **Hybrid third** — two indexes, fusion logic, real infrastructure. Near-free win when the corpus has rare tokens; can actively hurt on pure-prose corpora.
4. **Never swap embeddings first** — typically 2-3% gains for the biggest migration cost (re-embed the entire corpus). Save for last, when you have eval data proving it helps.

### 3. Orthogonal failure modes: dense and BM25 fail on different things

The Lesson 5 heart-line. Dense fails on rare tokens (sub-word tokenization + mean pooling averaging). BM25 fails on paraphrase (no concept of meaning — "the app starts" and "the app won't start" look similar because they share "app" and "starts"). Their errors rarely correlate, which is precisely why fusing them works. This is a general pattern: fusion helps exactly when you have retrievers whose failures are orthogonal. Two dense retrievers from the same model family are redundant. Dense + BM25 are near-orthogonal. Dense + BM25 + exact-phrase-match is three-way orthogonal. Beyond four retrievers, returns diminish as new retrievers start correlating with ones you already have.

### 4. Ranks vs scores: RRF keeps ranks, but ranks are born from scores

The Lesson 5 Q8 insight. RRF throws scores away — that is the whole mic drop. But ranks are what you get when you sort by score. Tune BM25's `k1` differently and a different document lands at BM25 rank 1. RRF is indifferent to the score scale but it **trusts** the ranks you hand it. Upstream scoring choices propagate through even when the downstream algorithm ignores the specific values. GIGO across algorithm boundaries.

### 5. Hybrid is not a free win

A theme Lesson 5 plants deep. On pure-prose corpora with no rare tokens, BM25's false-positive enthusiasm can sum into the RRF score and push wrong documents into the fused top-5, crowding out legitimate dense winners. Sometimes hybrid makes things worse — Salman's "serves four" multi-recipe query went from dense recall=0.50 to hybrid recall=0.00 before over-fetching rescued it. Rules: always A/B test both configurations on your eval set before shipping hybrid; over-fetch by 3x as a cheap default; be especially suspicious on natural-language-heavy corpora; consider query routing per query class.

### 6. Provenance is table-stakes, from ingest onward

Starting in Lesson 1's metadata discussion, concretized in Lesson 3's Chunk schema (source, position, char_range, parent_doc_id), and made unavoidable by Lesson 4's citation rendering — if chunks do not carry their provenance, you cannot cite, which means you cannot debug, which means the RAG system is a black box. Users do not trust black boxes; teams cannot fix what they cannot trace. "According to *pricing-and-plans.md* (chunk #2)..." is only renderable if every chunk has carried that metadata since the day it was created.

### 7. Grounding = where, abstention = what-if-nothing

The Lesson 4 comprehension-check insight. "Answer ONLY from context" is a positive rule — it tells the model WHERE to pull from when the answer IS in the context. "Say 'I don't know' if the answer isn't in context" is a negative rule — it tells the model WHAT TO DO when the context has nothing. These are different cases, not the same case twice. Without the first, the model drifts into parametric memory. Without the second, the model has a rule but no fallback, so it interprets "only use context" as "produce something from the context somehow" and stretches the most tangential sentence into a guess. Both slots need filling. This is why every production system prompt has both.

---

## Consolidated glossary (ESL-friendly, literal first then technical)

Plain-English meaning first — often with the origin, because the metaphors travel — then the technical meaning in context. Ordered roughly by the lesson they first appear in, with related terms grouped.

**Embedding** — plain: a small mark you embed inside something, like a stone embedded in a ring. Technical: a fixed-size vector of floats representing the meaning of a piece of text; similar meanings sit near each other on a "meaning map."

**Vector** — plain: an arrow pointing from one place to another; direction plus length. Technical: an ordered list of numbers; in RAG, usually 768 / 1024 / 1536 floats representing meaning.

**Cosine similarity** — plain: "cosine" comes from trigonometry, the function that turns an angle into a number between -1 and 1. Technical: `dot(a, b) / (norm(a) * norm(b))`; measures the angle between two vectors regardless of their length.

**Dot product** — plain: pair up the numbers and multiply them, then add up all the products. Technical: one scalar out of two equal-length vectors; the core operation behind cosine similarity and attention.

**Norm** — plain: size, length — the "normal" amount you'd expect. Technical: the length of a vector; `sqrt(sum(x_i^2))`, Pythagoras generalized to N dimensions.

**Matryoshka** — plain: Russian nesting dolls; open the big doll to find a smaller one inside, and so on. Technical: Matryoshka Representation Learning, a training trick where the first K dimensions of a 1024-dim vector are themselves a complete usable K-dim embedding.

**Tokenization** — plain: chopping a sentence into small pieces you can read one at a time. Technical: splitting text into sub-word units (BPE, WordPiece, SentencePiece) that the model processes one at a time.

**Mean pooling** — plain: take the average. Technical: averaging per-token hidden vectors into one fixed-size embedding; the source of dilution when inputs are long.

**HNSW** — plain: a multi-story library — skim the directory upstairs, then drill down floor by floor until you are in the right shelf. Technical: Hierarchical Navigable Small World; a graph-based approximate nearest-neighbor index where vectors exist in multiple layers and search greedily walks top-down.

**Recall** — plain: "did I remember to bring everything I needed?" Technical: of all the truly relevant docs, what fraction appeared in the top-k retrieval?

**Precision** — plain: "being on-target, not sloppy" — a precision screwdriver fits the exact slot. Technical: of the docs you returned in top-k, what fraction were actually relevant?

**MRR** — plain: "where in the list did the right answer show up?" Technical: Mean Reciprocal Rank, `1/rank_of_first_correct`, averaged across queries. Punishes "right answer at rank 5" that recall treats identically to rank 1.

**F1** — plain: the harmonic average of two numbers, which pays the most attention to the smaller one. Technical: `2 * (P * R) / (P + R)`; hits 1.0 only when both precision and recall are 1.0.

**Chunking** — plain: breaking bread; cutting something into bite-size pieces. Technical: slicing long documents into embedding-sized units.

**Recursive** (chunking) — plain: a function that calls itself with a smaller version of the problem. Technical: if splitting on the cleanest separator still leaves an oversized sub-piece, re-split it with the next-finer separator list.

**Semantic chunking** — plain: cut where the topic changes. Technical: embed sentences, compute cosine distance between consecutive pairs, cut where the distance exceeds the Pth percentile.

**Overlap** — plain: when two things share a piece of their edge. Technical: the N characters that appear at the end of one chunk and the start of the next, to preserve boundary context.

**Sandwich defense** (prompt) — plain: two slices of bread with filling in the middle. Technical: a prompt pattern that places rules both at the top and again as a brief reminder at the bottom, wrapping user content in the middle.

**Abstention** — plain: from Latin *abstinere*, "to hold back" — not voting, not drinking. Technical: the model declining to answer when the context does not support a grounded answer.

**Grounding** — plain: "your feet are on the ground, you are not floating." Technical: tying the model's answer to retrieved passages, not to its training data.

**System prompt** — plain: the director's instructions to the actor before the scene. Technical: the high-level rules sent to the model alongside each user turn, typically containing the persona, grounding rules, and output format.

**User prompt** — plain: the lines the actor actually speaks to. Technical: the per-turn payload with the numbered retrieved chunks, the user's question, and the reminder.

**Temperature** — plain: how hot the dice are — cold dice always land the same, hot dice roll wildly. Technical: the divisor applied to logits before softmax; controls sampling randomness. Low for factual tasks, high for creative ones.

**Citation** — plain: "see, here is where I read that." Technical: a reference to the source chunk that a claim came from; rendered in RAG as `[1]`, `[2]` markers mapped back to retrieved chunks.

**Regex** — plain: a tiny language for finding patterns in text, like a very powerful find-and-replace. Technical: regular expression, used in this track for citation parsing (`\[(\d+)\]`) and sentence splitting (`(?<=[.!?])\s+`).

**Lexical** — plain: "about words" (Greek *lexis*). Technical: retrieval that matches on exact word strings with no understanding of meaning.

**Sparse** — plain: "thinly scattered, not crowded" — a sparse forest has gaps between trees. Technical: a vector where most positions are zero; BM25's natural representation.

**Dense** — plain: "closely packed together" — a dense forest has trees everywhere. Technical: a vector where every position carries a meaningful nonzero value; embeddings are dense.

**Fusion** — plain: "melting two things into one" — like welding metal or mixing ingredients. Technical: combining multiple ranked lists into a single ranking.

**Reciprocal** — plain: "flipped around" — 1/x is the reciprocal of x. Technical: in RRF, `1/(k + rank)` so rank 1 is a large number and rank 100 is a tiny one.

**RRF** — the fusion algorithm. Sum `1 / (k + rank)` across every list, sort by the sum. Paper default k=60; k=20 when fusing top-5 from small corpora.

**Corpus** — plain: Latin for "body" — literally a body of writings. Technical: the document set your RAG searches over, also called a knowledge base or KB.

**Tradeoff** — plain: "trading one thing for another when you cannot have both." Technical: in RAG, recall vs precision, quality vs latency, control vs convenience.

**Acronym** — plain: a word made from initials, pronounced as a word (NASA, RADAR). Technical: the identifiers that look like noise to a dense embedder.

**Playbook** — plain: the book of planned plays a football team studies before games, so when a situation arises they know which play to call. Technical: the recommended tuning order for RAG quality (chunking -> rerank -> hybrid).

**Orthogonal** — plain: "at right angles" — two independent directions that do not interfere. Technical: in metadata, independent axes that combine freely; in retrieval, failure modes that do not overlap.

**Mic drop** — plain: a rapper literally dropping the microphone after a killer line. Technical: the move in a lesson that changes how you see everything before it.

**Footgun** — plain: a tool that lets you "shoot yourself in the foot" by accident. Technical: a convenient-looking pattern that silently degrades your system. Hybrid on pure prose is a footgun.

**False positive** — plain: a result flagged as a match that shouldn't be. Technical: a retrieved document that looks relevant to the scoring function but isn't actually useful.

**Dilution** — plain: weakening something by mixing in water — orange juice plus water is diluted orange juice. Technical: the quality loss when multiple signals average together and drown each other out (mean pooling dilution; RRF dilution when BM25 noise pushes out dense wins).

**GIGO** — garbage in, garbage out. Old CS saying: no processing step rescues bad inputs.

**Upstream / downstream** — plain: river vocabulary — upstream is closer to the source, downstream is closer to the mouth. Technical: earlier vs later in a processing pipeline.

**Naming collision** — plain: two different things accidentally sharing a name. Technical: in this track, BM25 `k1`, RRF `k`, and top-`k` are all called "k" — always disambiguate.

**Over-fetch** — plain: grab more than you need, then keep the best. Technical: pulling `top_k * 3` (or 5, or 10) candidates per retriever before fusing, then truncating after fusion.

**Saturation** — plain: full, cannot absorb any more (a saturated sponge cannot hold more water). Technical: BM25's `k1` knob — the point where adding more term occurrences stops adding score.

**Diminishing returns** — plain: each extra unit helps a little less than the previous one. Technical: the economic principle behind BM25 saturation and retriever-count plateaus.

**Asymptote** — plain: a line a curve approaches forever without quite touching. Technical: BM25's score ceiling `(k1 + 1)` as term frequency grows unbounded.

**Hit density** — plain: how packed together the hits are, not how many there are. Technical: hits per unit of document length; what BM25 rewards, not raw hit count.

**Grid search** — plain: trying every combination in a grid, spot by spot. Technical: exhaustive parameter sweep; cost grows exponentially with parameter count.

**Bayesian optimization** — plain: a smarter guess-and-check that uses previous results to aim the next guess. Technical: a cheaper alternative to grid search, still needs labeled data.

**Scale-free** — plain: the meaning doesn't depend on the scale you measure in. Technical: a property of ranks that makes them fusable across retrievers with different score ranges.

**Inverted index** — plain: flipped from the usual layout. Normal: document -> words. Inverted: word -> documents. Technical: the core data structure behind BM25 / Lucene / Elasticsearch; stores only nonzeros.

**CSR** — plain: a compressed way to store a table that is mostly zeros. Technical: Compressed Sparse Row; SciPy / sklearn's standard for sparse matrix storage.

**Order of magnitude** — plain: a factor of 10. Three orders of magnitude = a factor of 1000. Technical: the scaling language for talking about costs (`1M docs * 500K vocab * 4 bytes = 2 TB` dense vs `2.4 GB` inverted).

**Plateau** — plain: a flat-topped mountain; a long level stretch. Technical: the flat region of a tuning curve where additional effort stops paying off.

**Workhorse** — plain: a strong reliable farm horse — not glamorous, just the animal that does the daily work. Technical: an unglamorous tool that handles most of the load. BM25 is lexical retrieval's workhorse.

**Distractor** — plain: something that pulls your attention away from the real target. Technical: a wrong document that looks tempting to a retriever (the raw-egg miso-ramen bait; the HVAC "cooling" article; the Phoenix-X1 decoy with matching symptom words).

**Chunk-specific keyword** — plain: a word that appears only in one chunk of a document, not throughout. Technical: an eval check stricter than doc-level recall — "did the chunk containing the answer appear?"

**Signal vs noise** — plain: the voice on the radio vs the static around it. Technical: relevant vs irrelevant documents in a ranking; hybrid-on-prose can invert the two.

**Query routing** — plain: looking at the letter, then deciding whether to mail it, email it, or walk it over. Technical: inspecting each query at runtime and routing it to different retrievers based on its characteristics.

**A/B test** — plain: running two variants side by side to see which performs better. Technical: the rigorous way to decide whether to ship hybrid: dense-only vs hybrid on the same eval set, compare metrics.

**Ground truth** — plain: what actually happened, not what someone claimed happened. Technical: the hand-labeled correct answers your eval set uses to measure everything against.

**Conventional wisdom** — plain: the widely accepted belief, which may or may not be right. Technical: "hybrid always helps" is conventional wisdom; only your eval set can tell you whether it's right for your corpus.

**Purity (of an algorithm)** — plain: not mixed with other things; unchanged from its base form. Technical: RRF's purity is its zero-tuning design; violating it (per-retriever `k`, weighted RRF) gains power at the cost of requiring eval data.

**Cross-encoder** — plain: one encoder reading the query and document together. Technical: a reranker architecture that outputs a single relevance score for a (query, doc) pair; slow but accurate.

**Bi-encoder** — plain: two encoders, each reading one side independently. Technical: what embedding models are — encode query and doc separately, compare by cosine. Fast, coarse.

**Parametric memory** — plain: the stuff the model remembers from its training, stored in its parameters. Technical: the world knowledge baked into the weights; RAG explicitly tries to override it when context is authoritative.

**Commodity (vs moat)** — plain: sugar is a commodity (one brand is like another); the moat around a castle is the defensive ditch competitors cannot cross. Technical: the LLM is a commodity (swappable providers); your retrieval + data + eval set is the moat.

**Table-stakes** — plain: the minimum chips to sit down at the poker table. Technical: the feature you must have to be taken seriously. Citations are table-stakes in 2026.

**Vibe** — plain: the "feel" of something, with no measurement. Technical: the mode of tuning you should never be in. Scorecards replace vibes.

---

## Production checklist (synthesized across all 5 lessons)

What to actually do when you start a new RAG project in 2026.

- [ ] **Scope & corpus.** Pick a narrow-enough domain that `recall@5 >= 0.8` is reachable. For a broad corpus, budget for re-rank + hybrid from day one.
- [ ] **Chunking: recursive 500 chars + 80 overlap (16%).** Separator hierarchy `["\n\n", "\n", ". ", " ", ""]`. This is Lesson 3's production default and the Lesson 4 + 5 baseline. Earn the right to switch to something fancier with eval data, not vibes.
- [ ] **Metadata augmentation.** Prepend doc title + section heading to each chunk before embedding. Typical gain: 5-10% recall@5 for free.
- [ ] **Provenance fields on every chunk.** `source`, `doc_id`, `chunk_index`, `char_start`, `char_end`, `parent_doc_id`, `last_updated`, plus any axes you might filter on (tenant, language, product_tier, visibility, category). Metadata decisions at ingest are nearly impossible to change later without full re-ingest.
- [ ] **Embeddings: 1024-dim Matryoshka model, provider-agnostic.** Jina v3, OpenAI text-embedding-3, BGE-M3, Voyage, Cohere. Pick for price, privacy, quality, or free-tier generosity — you can swap later. Do NOT swap first as a quality fix.
- [ ] **Asymmetric tasks when supported.** `retrieval.passage` at ingest, `retrieval.query` at query time (Jina, Cohere, Voyage). OpenAI is symmetric; skip the flag.
- [ ] **BYOE into Chroma.** `PersistentClient(path="./chroma_data")`, `get_or_create_collection("...", metadata={"hnsw:space": "cosine"})`, idempotent ingestion guard via `collection.count() > 0`. Compute vectors externally and pass `embeddings=[...]` to `add()`.
- [ ] **System prompt: the sandwich.** Persona + numbered rules at the top:
  1. Answer ONLY from context; do NOT use outside knowledge (positive + negative in one rule).
  2. If context does not contain the answer, reply with EXACTLY: *committed refusal phrase* (the one string you can regex-monitor).
  3. Every claim gets a `[n]` citation marker.
  4. Be concise (2-4 sentences unless asked otherwise).
  5. Do not invent numbers / codes / quantities / proper nouns.
- [ ] **User prompt.** Markdown-sandwich the retrieved chunks with numbered labels (`[1] (source: ..., chunk #...)`), then the question, then the reminder clause. Consider XML wrapping (`<sources>`, `<source id="N">`) when the corpus has user-generated content — structural separation defends against prompt injection.
- [ ] **Temperature 0.1.** Low for factual / grounded / citing tasks. Always.
- [ ] **Citation regex `\[(\d+)\]`.** Parse the model's output, map back to retrieved chunks via index, render a `Sources:` block. Fallback: if no markers emitted, print all retrieved chunks labeled "retrieved" so you can still audit.
- [ ] **Minimum viable scorecard.** `recall@k`, `precision@k`, `MRR`, `chunk_hit@k` — measured at the k you actually feed the LLM (usually 5). Abstention rate as a separate generation-layer metric.
- [ ] **Golden dataset design.** 20-100 hand-labeled queries with difficulty tiers: easy (direct keyword match), medium (paraphrased), hard (rare-token or multi-doc), unanswerable (abstention probes). A scorecard always at 1.0 is a broken scorecard — add harder queries until real numbers surface.
- [ ] **Tuning order.** Chunking tweaks first (cheapest, biggest lever, ~1 min per experiment). Reranker second (one extra API call, noticeable precision gain). Hybrid third. NEVER swap embeddings first.
- [ ] **Hybrid (BM25 + dense + RRF) when you have identifiers, codes, SKUs, proper nouns, acronyms.** Use `rank_bm25` BM25Okapi defaults (`k1=1.5`, `b=0.75`). RRF `k=60` for production (top-20+ fusion); `k=20` for small corpora or top-5 fusion. **Over-fetch by at least 3x** before fusing, then truncate. Always A/B test dense-only vs hybrid on your eval set before shipping — hybrid can hurt on pure-prose corpora.
- [ ] **Per-query eval inspection.** Aggregate MRR can hide a specific query type regressing badly. Always inspect per-query failures before trusting an aggregate win.
- [ ] **Query routing when the workload mixes types.** Identifier-like tokens (uppercase-plus-digits, quoted strings, acronyms) -> hybrid; pure natural language -> dense-only. Notion, Linear, Zendesk do this.
- [ ] **Production observability.** Log every query, every top-k, every citation, every refusal. Watch the abstention rate — 5-25% is healthy for a well-scoped KB; above 30% suggests the model is over-cautious; below 5% suggests it is confidently guessing.

---

## Lesson dependency map

How the lessons stack, who depends on whom.

```
Lesson 1 — Embeddings (text -> vector, cosine similarity)
  |
  |   text -> vector primitive + "length matters"
  v
Lesson 2 — Vector store (Chroma + HNSW + metadata filters)
  |       |
  |       |   persistence + idempotent ingest + where-filters
  |       v
  |       (used everywhere downstream as the storage layer)
  |
  |   length matters, applied
  v
Lesson 3 — Chunking (recursive + overlap is the 2026 default)
  |
  |   chunks feed into Chroma via add()
  v
Lesson 4 — Retrieval + Generation (the full RAG loop)
  |   retrieve -> build_prompt -> generate -> render
  |   + recall@k / precision@k / MRR / chunk_hit
  |   + the tuning playbook: chunk -> rerank -> hybrid
  |
  |   identified rare-token failure; tuning playbook points here
  v
Lesson 5 — Hybrid retrieval (BM25 + dense + RRF)
  |   extends the retrieve step in the Lesson 4 loop
  |   BM25 runs alongside Chroma; RRF fuses their rankings
  v
(Lesson 6 — Reranking, next)
```

Lesson 1 is foundational: every vector used anywhere in the track comes from its `embed()`. Lesson 2 wraps the vector in persistence + metadata + HNSW; that storage layer is reused unchanged in Lessons 3-5. Lesson 3's recursive chunks become the ingest input for Lessons 4-5. Lesson 4 is the first fully-integrated product — it uses Lessons 1-3 as-is and adds generation, prompting, evaluation, and the tuning playbook. Lesson 5 extends the retrieve step of Lesson 4's loop by running BM25 in parallel and fusing with RRF; everything else in the loop (prompt sandwich, generation, citations, eval) is inherited unchanged.

---

## What's next (roadmap)

Lesson 6 is **reranking** — the cross-encoder layer that takes hybrid's top-20 and re-scores them by reading the query and document together, giving the highest-quality retrieval step 2 of the tuning playbook can buy. After that, likely candidates in priority order: **query expansion / HyDE** (rewrite weak queries into richer ones before retrieval), **metadata filtering strategies at scale** (multi-tenant access control, freshness, per-user filters), **agentic retrieval** (letting the LLM call retrieve() iteratively when the first result is weak), and **production observability** (abstention-rate dashboards, query-class routing, regression detection on the scorecard). The bones of the pipeline are now in place — everything after this is about making it smarter, safer, and measurable at scale.
