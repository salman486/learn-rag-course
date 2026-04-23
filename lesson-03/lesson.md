# Lesson 3 · Chunking That Doesn't Destroy Meaning

## Tour: Lesson 3 — Chunking That Doesn't Destroy Meaning

### Intro

## Why this lesson exists

In lessons 1 and 2 you learned how to embed short strings and store them in a vector DB. Every text you embedded was already bite-sized: one animal description, one sentence.

Real RAG is not like that. You feed it PDFs. Manuals. Long essays. Meeting notes that sprawl across a hundred pages.

You cannot embed a 10,000-word document as one vector. Two reasons:

**1. The embedding model has a window.** Jina's embedding model, like every other, has a maximum input size. Go over it and the model either refuses or silently truncates the rest. You lose whatever the model did not see.

**2. Mean pooling blurs meaning.** Recall lesson 1: an embedding model reads your text, produces one vector *per token*, and then averages them together into one final vector. The longer the input, the more averaging happens. A 10,000-word essay about cities, ambition, history, art, and work gets smooshed into a single point in vector space — a point that is not really *about* anything specific anymore. That is **semantic dilution**. ("Semantic" = to do with meaning. "Dilution" = watering down, like adding water to juice until you cannot taste the juice anymore.) The signal gets drowned in the average.

The fix is called **chunking**: slice the document into pieces small enough that each piece is still *about something*, then embed each piece separately and store them all. At query time, you retrieve the most relevant pieces and hand those to the LLM.

## What we are going to do in this project

We take one real essay — Paul Graham's *Cities and Ambition* (about 3,000 words) — and chunk it **three different ways**:

1. **Fixed-size chunking** — slice every 500 characters. Dumbest possible strategy. A caveman splitter.
2. **Recursive chunking with overlap** — the industry default. Try to split on paragraph breaks first; if a paragraph is too big, fall back to line breaks; then sentences; then words. Add a little overlap so sentences that land on a boundary do not get orphaned.
3. **Semantic chunking** — embed every sentence, measure the cosine distance between consecutive sentences, and cut wherever the topic shifts. Sounds smarter. We will see whether it *is*.

Then we embed one query — *"what makes a city ambitious"* — and see which strategy retrieves the most useful top-3 chunks for that query.

By the end you will know which strategy to reach for in production, and — more importantly — **why**. There is a 2026 punchline to this lesson that might surprise you. ("Punchline" in everyday English is the line at the end of a joke that makes you laugh; here it means the surprising finding at the end of the lesson.) We will get there.

---

### 1. The corpus: one real essay, chosen on purpose (`agent-1/data/essay.txt` lines 1–90)

## The corpus — one real essay, chosen on purpose

This is the document we are going to chunk: Paul Graham's *Cities and Ambition*, roughly 3,000 words, 45 paragraphs of real writing.

### Why this specific essay?

Because it **drifts between subtopics**. Read the table of contents of your own eyes as you scroll:

- It opens talking about New York, money, Silicon Valley, power.
- It swings into Cambridge, Boston, intelligence.
- Then a historical detour: Leonardo, Florence, Milan.
- Then personal anecdote about Berkeley.
- Then a long passage about *which city sends which message* (LA = fame, DC = access, Paris = style, London = aristocracy).
- Then the philosophical closer: do you even *need* to live in a great city to do great work?

Semantic chunking's whole claim to fame is that it can detect those topic shifts and cut there. If we chunked a document where every paragraph was about the same thing, semantic chunking would have nothing to do and its top-3 would look identical to everyone else's. PG essays are perfect for the demo because they drift.

### Why real, not synthetic?

You will see real RAG behavior only on real writing. Synthetic test essays look too neat; every paragraph has a clear topic sentence, every section has a header. Real essays have footnotes, em-dashes, parentheticals, quotes, and run-on sentences that make splitters behave in ways you did not predict. That is the whole point of working on a real corpus.

### A small domain note

The essay uses "Cambridge" to mean Cambridge, Massachusetts (home of Harvard and MIT) — **not** the one in England. PG mentions both but they are different cities. If your top chunks say things like *"Cambridge feels like a town whose main industry is ideas"*, he means the American one.

---

### 2. The Chunk schema — every field earns its keep (`agent-1/main.py` line 15)

**Annotation:** The Chunk schema — every field earns its keep

## Every chunk carries its metadata — no exceptions

Before we look at the chunkers themselves, stop at this one line. It defines the shape of a chunk everywhere in this program.

```python
Chunk = namedtuple("Chunk", ["text", "strategy", "position", "char_range", "source", "parent_doc_id"])
```

Every chunker in this file produces `Chunk` objects. Every `Chunk` carries six fields:

- **text** — the actual string we will embed.
- **strategy** — which chunker produced this chunk (fixed / recursive / semantic). Useful for side-by-side debugging later.
- **position** — the chunk's index within the strategy's output (0, 1, 2…). Lets you reconstruct order.
- **char_range** — a `(start, end)` tuple showing where this chunk came from in the original essay. Lets you verify there are no gaps, no overlaps you did not expect, no text that fell on the floor.
- **source** — the filename the chunk came from.
- **parent_doc_id** — a stable ID for the original document. If you later ingest 500 PDFs into Chroma, you will need this to group chunks back into "documents" for deduplication, deletion, and citation.

### Why this matters — the production reason

This is what makes **citations** possible.

When a user asks your RAG system a question, the LLM generates an answer using the retrieved chunks. Users want to know *where that answer came from*. Without `source` + `parent_doc_id` + `position` + `char_range`, you cannot tell them. You just have a cloud of text pieces.

With these five fields, you can render:

> "According to *Cities and Ambition* by Paul Graham (paragraphs 5–6): great cities attract ambitious people…"

That is **provenance**. ("Provenance" in everyday English means the origin or ownership history of something — like tracing a painting back to the artist who made it. In RAG it means tracing an answer back to the source chunks it was built from.) Every serious RAG system tracks this. Skip metadata now and you will bolt it on in pain later.

### One more reason: debugging

When a retrieval result is bad, you need to know *which strategy produced it* and *where in the document it came from*. That is what `strategy` and `char_range` give you. They are cheap to carry and invaluable when something goes wrong.

---

### 3. Strategy 1 — fixed-size chunking (`agent-1/main.py` lines 37–50)

**Annotation:** Caveman splitter: cuts every 500 chars, ignores meaning

## Strategy 1: fixed-size chunking — the caveman splitter

```python
def chunk_fixed(text, size=500):
    for i, start in enumerate(range(0, len(text), size)):
        piece = text[start:start + size]
        ...
```

This is as dumb as it gets. Walk through the text 500 characters at a time. When you hit 500, cut. Do not look at the content. Do not care what comes before or after the cut. Just cut.

### Analogy

Imagine you have a loaf of bread and a ruler, but no knife. You only have a guillotine that drops exactly every 10 centimeters. Sometimes it cuts between two slices cleanly. Sometimes it bisects a slice. Sometimes it comes down right through a raisin. The guillotine does not care. It just drops every 10 cm.

That is fixed-size chunking.

### What goes wrong

Because the splitter has no idea what text is, it will gleefully:

- Cut **mid-word**: `...attracts ambitio` [CUT] `us people. You can sense...`
- Cut **mid-sentence**: `...you should make more` [CUT] ` money. There are other...`
- Cut **mid-paragraph**, losing the thought.
- Split a quoted phrase so the opening quote is in chunk 4 and the closing quote is in chunk 5.

When you embed a chunk that starts with `us people. You can sense...`, the embedding model has no clue what `us` refers to. The resulting vector is noisy. Retrieval quality drops.

### So why is this code here?

As a **baseline**. ("Baseline" = the minimum-effort version you compare everything else against. If your fancy strategy cannot beat the caveman, your fancy strategy is not working.) Whenever someone tells you their new chunking method is amazing, your first question should be: amazing *compared to what*? Fixed-size is the answer. It is the control group.

Also, honestly — there are a few domains where fixed-size is perfectly fine. Codebases where you are chunking log lines of known format. Sensor readings. Chat transcripts where every line is one turn. For prose it is a disaster. For prose, keep reading.

---

### 4. Strategy 2 — recursive chunking with overlap (`agent-1/main.py` lines 52–114)

**Annotation:** The industry default: separator hierarchy + overlap

## Strategy 2: recursive chunking with overlap — the production default

This is the most important function in the file. It is what you will use in real projects 90% of the time.

### The core idea: try big separators first, fall back to smaller ones

Look at line 54:

```python
separators = ["\n\n", "\n", ". ", " ", ""]
```

That list is the **separator hierarchy**, ordered from best to worst:

1. `"\n\n"` — paragraph breaks. The ideal cut point. A paragraph is usually one complete thought; splitting between paragraphs preserves meaning.
2. `"\n"` — line breaks. Still decent; preserves lines of dialog or list items.
3. `". "` — sentence boundaries. Not as clean as paragraphs (you could split a related pair of sentences) but still readable.
4. `" "` — word boundaries. At least you will not cut mid-word.
5. `""` — empty string. Last resort. Character-level cut. We only reach this if a single word is somehow longer than our chunk size, which is rare but possible (think URLs, hashes, concatenated IDs).

### Analogy

Imagine you are a book editor with a 500-word limit per page.

- First you try to end pages on **chapter breaks** (`\n\n`). Clean.
- If a chapter is bigger than 500 words, you split on **paragraph breaks** (`\n`). Still fine.
- If a single paragraph is bigger than 500 words, you split on **sentence ends** (`. `).
- If a single sentence is bigger than 500 words (rare!), you split on **word boundaries** (` `).
- And only if a single word is bigger than 500 characters do you split mid-word.

That is what "recursive" means here: at each level, if the chunk is still too big, *recurse* into the next-finer separator.

### The overlap trick

Look at lines 90–93:

```python
if i > 0 and overlap > 0:
    prev_tail = raw_chunks[i - 1][-overlap:]
    piece_with_overlap = prev_tail + piece
```

Every chunk (after the first) is prefixed with the last **80 characters of the previous chunk**. Why?

Imagine a chunk ends with: *"…The reason Cambridge is the intellectual capital is"* and the next chunk begins with *"not just that there's a concentration of smart people…"*. Without overlap, the second chunk has no idea it is completing a thought from the first. The embedding of the second chunk will be noisy. With 80-character overlap, the second chunk's embedding gets a hint of the context it is continuing.

This is the RAG equivalent of a TV show's *"previously on…"* recap — a short reminder at the start of each chunk so the reader (the embedding model) knows what came before.

### Experiment prompts

- **Try `chunk_size=100`.** Watch every paragraph blow apart. You will see the separator hierarchy *fall through* all the way down because no paragraph fits in 100 chars. Pay attention to which separator the splitter settles on.
- **Try `overlap=0`.** Run the script and look at the recursive top-3 afterward. Is it worse?
- **Try `overlap=200`.** Chunks get fatter. Your vector DB stores more duplicated text. In production this is a cost/quality tradeoff you will tune with an eval set.

### Why this is the industry default

Because it preserves natural boundaries when it can, degrades gracefully when it cannot, and the overlap catches the edge cases. ("Edge case" = a rare input that breaks the normal happy path — here, a paragraph that happens to be bigger than chunk size.) Every LangChain tutorial you will ever read uses this. Every production RAG stack I have seen uses this. You should too, as your default.

---

### 5. Strategy 3 — semantic chunking (`agent-1/main.py` lines 116–163)

**Annotation:** Embed every sentence, cut on topic shifts — costs 100x more calls

## Strategy 3: semantic chunking — adaptive boundaries, real cost

### The algorithm in six steps

1. Split the essay into **sentences** (line 117). We use a simple regex — `re.split(r'(?<=[.!?])\s+', text)` — which splits on whitespace that follows a `.`, `!`, or `?`. Not perfect (it trips on "Mr. Smith"), but good enough, and it avoids pulling in NLTK.

2. **Embed every sentence** in one Jina batch (line 121). This is the expensive step — for a 3,000-word essay, roughly 100 sentences, each costing one embedding. The other two chunkers only embed the final chunks (about a dozen embeddings); this one embeds *every sentence*.

3. For each consecutive pair of sentences, compute **1 - cosine similarity** (lines 123–126). That is the cosine *distance*. Small distance = sentences are about the same thing. Large distance = topic shift.

4. Find the **percentile-based threshold** (line 128): the 90th percentile of all distances. In plain English: *"the biggest 10% of gaps in the essay"*. Anywhere the gap between two consecutive sentences is in that top 10%, that is a chunk boundary.

5. **Walk through the essay** and start a new chunk whenever the distance exceeds the threshold (lines 132–146).

6. Return chunks, each with its metadata.

### Analogy

Think of a documentary editor cutting on subject changes. They watch the raw footage. They do not cut every 30 seconds. They cut when the speaker pivots to a new topic — when the *feel* of the scene shifts. Semantic chunking tries to do the same thing automatically, using cosine distance as a proxy for "feels like a new topic".

### Why percentile-based instead of absolute threshold

If you hardcoded a threshold like *"cut whenever distance > 0.3"*, you would have to re-tune it for every corpus. Scientific papers cluster tight — distances are small across the whole doc. Casual essays drift more. By using a **percentile of this document's own distances**, the threshold adapts. You always get roughly the same number of cuts whether the doc is a physics paper or a blog post.

### Experiment prompts

- **Try `percentile=70`.** Now 30% of gaps count as boundaries. You will get far more, far smaller chunks. Watch the chunk count explode.
- **Try `percentile=99`.** Now only the single biggest gap counts. You will get roughly one giant chunk. It reverts to "no chunking at all".
- **Try replacing `jina-embeddings-v3` with a smaller model.** Boundaries move — because a cheaper model measures semantic distance differently.

### The honest cost

Semantic chunking requires **one embedding call per sentence**, often 100+ calls for a single document. Recursive is basically free — it is just string operations, with one embedding call for the final chunks. If you have a 10,000-document corpus, semantic chunking is 100x more API calls than recursive. That adds up to real money and real latency.

There is also a **deeper problem** — one that made us put this technique last, not first. That is the next step.

---

### 6. The showdown — one query, three top-3 lists (`agent-1/main.py` lines 186–228)

**Annotation:** Three chunkers, one query, three top-3 lists

## The showdown — one query, three top-3 lists

This is `main()`. It ties everything together.

### What happens

1. Load the essay and print its size (line 190–196).
2. Run all three chunkers on the same text (lines 198–200).
3. Print a size-distribution summary for each strategy — chunk count, mean size, min, max (lines 202–205). This is where you first see each strategy's personality:
   - **Fixed** is dead-flat: every chunk is 500 chars except the last one.
   - **Recursive** has variance — chunks cluster around 400–500 because the splitter is packing as full as it can without crossing a separator.
   - **Semantic** has wild variance — some chunks 90 chars, some 1000+, because the cuts are driven by topic shifts, not size.
4. Embed the query — *"what makes a city ambitious"* — once (line 208).
5. Embed all chunks, in one batch per strategy (lines 210–212). Three Jina calls total here, plus the sentence embeddings semantic chunking already did.
6. Rank every chunk against the query by cosine similarity and print the top 3 (lines 214–216).

### Why this specific query

The query targets a **specific subtopic buried in the middle** of the essay. PG talks about ambition in many ways across the 3,000 words, but the direct answer — *cities send messages about what kind of ambition to have* — lives in a few specific passages. A good chunker will surface those passages. A bad one will surface tangential chunks (the Leonardo bit, the Impressionists bit) that are near the right topic but not directly answering.

This is closer to how real users query RAG systems than a vague *"tell me about cities"*. Real questions point at real subtopics.

### How to judge the output

When you run the script, you get three blocks. For each top-3:

- Read the first hit. Does it **directly answer** the query?
- Read hits 2 and 3. Are they **supporting context** for the same answer, or are they tangentially-related topics that happen to share vocabulary?
- Compare the **cosine scores**. A big gap between hit #1 and hit #3 means the retriever is confident. A narrow gap means it thinks they are all about equally relevant — which can be good (consistent chunks) or bad (nothing stands out).

You will probably find the recursive top-3 looks the most coherent. That is not an accident. That is the punchline of the lesson — which we are going to look at next.

---

### 7. The 2026 industry reality — the mic drop (`agent-1/main.py` lines 222–231)

**Annotation:** Recursive 69% vs semantic 54% — the 2026 mic drop

## The 2026 industry reality — this is the mic drop

("Mic drop" — literally, a performer dropping the microphone after nailing a closing line. Here it means the ending fact that changes how you see everything that came before.)

Look at what this `--- Verdict ---` block actually says. It does not hand you a winner. It hands you **evidence** and tells you to read the chunks yourself.

### The surprising finding

Semantic chunking **sounds** like it should win. It is the cleverest algorithm. It adapts to the document. It cuts on topic shifts, exactly where a human would cut. And yet — in recent benchmarks on real documents — it does not.

### The numbers

**Vecta benchmark, February 2026** — tested chunking strategies on long-form retrieval tasks:

- **Recursive 512-token**: ~69% retrieval quality
- **Semantic chunking**: ~54% retrieval quality
- **Fixed-size**: ~48% retrieval quality

**Vectara, NAACL 2025** paper — found the same pattern on a different eval.

That 15-point gap between recursive and semantic is not a rounding error. It is the difference between a production-ready retriever and one that needs more work.

### Why semantic under-performs

Semantic chunking has a **failure mode** that only shows up at retrieval time, not at chunking time.

("Failure mode" = the specific way a system fails. Like *"this car's failure mode is that it stalls in cold weather."*)

When semantic chunking detects a topic shift, it cuts. If the document drifts rapidly — like PG's essays, which pivot every few sentences — it keeps cutting. The result: many **very short chunks**, often 40–80 tokens each. Read one of those chunks in isolation and it looks great: it is *tightly about one thing*. The embedding is crisp. Retrieval latches on.

But then the chunk gets handed to the LLM. And the LLM is looking at 40 tokens of text with no surrounding context. The sentence before — which would have told the LLM *who* "he" refers to, or *which city* is being discussed — is in a different chunk that did not retrieve. The LLM **starves for context**. ("Starves" here means: does not have enough of what it needs to function well — like a plant starving for sunlight.) Answers get shallower. Hallucinations increase.

Recursive, with its 500-character chunks and 80-character overlap, does not have this problem. Every chunk is big enough to carry its own context. The overlap carries cross-boundary thoughts. Simpler. Dumber. Wins on real benchmarks.

### When to actually reach for semantic

Not never. But not by default.

- **Highly structured documents** where topic shifts really are dramatic and sparse — like legal contracts, where a new section is genuinely a new subject.
- **Short documents** where over-splitting does not matter because the whole doc fits in one LLM call anyway.
- **When your eval metrics prove it works better** on your specific corpus and query distribution. Run the benchmark. Do not trust the marketing.

### The lesson

Recursive with overlap is the **production default**. ("Production default" = what you pick when nothing specifically tells you to pick something else. The safe, boring, works-almost-everywhere choice.) Pick it first. Earn the right to pick something else with evidence.

---

### 8. Summary & Key Takeaways (`agent-1/README.md` lines 1–30)

**Annotation:** Summary & Key Takeaways

## Summary & Key Takeaways

### What each strategy does

- **Fixed-size chunking** — slice the text every N characters. Ignores content, cuts mid-word and mid-sentence. Use as a baseline only, or for structured inputs where cuts don't matter (log lines, sensor data).
- **Recursive chunking with overlap** — try big separators first (`\n\n`), fall back to smaller ones (`\n`, `. `, ` `). Add a small overlap between chunks so thoughts that land on a boundary are not orphaned. The production default.
- **Semantic chunking** — embed every sentence, measure cosine distance between consecutive sentences, cut at the biggest gaps (percentile threshold). Adaptive, expensive, and — on most real documents in 2026 benchmarks — does not actually retrieve better than recursive.

### When to use which

| Situation | Use |
| --- | --- |
| Most RAG projects | **Recursive + overlap** |
| Log lines, sensor readings, chat turns | Fixed-size |
| Highly structured docs (contracts, specs) | Semantic, maybe |
| Anything else | Recursive first. Earn the right to switch with evals. |

### Key terms to remember

- **Chunk** — one piece of a document that gets embedded and indexed as a unit.
- **Chunk size** — how many characters (or tokens) per chunk. 500 chars / 512 tokens is a common default.
- **Overlap** — the N characters shared between consecutive chunks. 10–20% of chunk size is typical. Prevents boundary amnesia.
- **Separator hierarchy** — the ordered list of strings to split on, best-first (paragraph → line → sentence → word → character).
- **Percentile breakpoint** — in semantic chunking, the cutoff distance above which we declare a chunk boundary. "90th percentile" = the top 10% of gaps in this document.
- **Semantic dilution** — the quality loss you suffer when you embed too much text as one vector: mean pooling smooshes distinct topics into one blurry point.
- **Provenance** — the metadata (`source`, `position`, `char_range`, `parent_doc_id`) that lets you trace an LLM's answer back to the chunks it came from. Required for real-world citations.

### The main takeaway

Clever is not the same as useful.

Semantic chunking is the most sophisticated of the three strategies. It is also the one that loses in benchmarks. Recursive chunking is old, boring, and more or less a pile of string operations — and it wins, because it produces chunks that are consistently *big enough to carry their own context* and *overlap enough to survive boundary cases*. Those two properties turn out to matter more than "clever cuts".

In your own RAG work: start with recursive + overlap. Build your eval set. Measure. Only swap in something fancier if the numbers tell you to. Never because it sounds smarter.

### What comes next

Lesson 4 will cover **retrieval at scale** — hybrid search (dense + sparse), re-ranking, and query transformations. You now have chunks you can trust. Next we will see how to find the *right* ones.
