# Lesson 4 — Retrieval + Generation: Your First Full RAG Loop

> This file is the verbatim content of the Diffity tour for lesson 4. It mirrors what's in the browser, step by step, so you can re-read the tour without opening Diffity. Line references point at the real files in `lesson-04/agent-1/`.

## Intro

In lessons 1-3 you learned three pieces of machinery with no glue: embeddings, Chroma, chunking. Today is the glue.

We turn retrieved chunks into a prompt, call an LLM, and stitch it all into one function called answer() that takes a question and returns an answer with citations. This is the canonical RAG loop — the pattern behind Perplexity, enterprise support bots, Notion Q&A, every 'ChatGPT with your docs' product.

Quick glossary for this tour:
- glue (plain: the sticky stuff that holds paper together; technical: the connecting code that wires separate systems into one pipeline)
- canonical (plain: the standard, textbook version; technical: the reference pattern people build on)
- flying blind (plain: a pilot flying without instruments; technical: shipping a system you can't measure, so you don't know when it breaks)

We will also measure retrieval, because if you don't measure it you are flying blind. By the end of this tour you will: (1) recognize the 4-stage retrieve-format-generate-render pipeline, (2) understand the prompt sandwich and why placement matters, (3) know when a RAG answer should refuse, and (4) compute recall@k on a tiny golden set to prove the system actually works.

---

## 1. The 4-line product

*`lesson-04/agent-1/main.py` lines 266–274*

This is the whole product in four lines. Every RAG system you will ever build, no matter how fancy, collapses to this shape:

  1. RETRIEVE — pull the top-k most relevant chunks from a vector store.
  2. BUILD PROMPT — pack those chunks around the user's question with rules on top.
  3. GENERATE — hand the packed prompt to an LLM and get a string back.
  4. RENDER — tag the sources and return answer + citations.

In ASCII:

    query
      |
      v
  [retrieve k chunks] --> [build prompt: rules + context + question] --> [LLM]
                                                                          |
                                                                          v
                                                        [answer + Sources: ...]

That is it. Everything in this tour — every file, every function — either feeds into one of these four stages or evaluates how well they work.

A term we will use a lot: 'grounded' (plain: your feet are on the ground, you are not floating; technical: the model's answer is tied to — and only to — the retrieved passages, not to its training data). A grounded answer is one you can point to a source for. An ungrounded answer is a guess in a trench coat.

This function is 9 lines including the return dict. That is the point. The hard part of RAG is not the code — it is the data (what you retrieve) and the contract (what you tell the model to do with it). The code is almost always this short.

---

## 2. The corpus — a fake SaaS we can actually test

*`lesson-04/agent-1/data/docs/pricing-and-plans.md` lines 1–15*

Meet Nimbus — a fictional note-taking + AI-search app we invented to give you something concrete to search over. Six markdown files simulate a real documentation site: getting-started, pricing-and-plans, ai-search, data-export-and-privacy, integrations, and troubleshooting.

Two terms worth nailing before we move on:

- 'corpus' (plain Latin: the body. Originally it meant a human body; over centuries it came to mean 'a collected body of writings'. Technical: the document set your RAG searches over — also called a 'knowledge base' or 'KB'.)
- 'ground truth' (plain: what actually happened, as opposed to what someone claimed happened; technical: the verified-correct answer you evaluate the system against. In RAG, ground truth often means 'which documents contain the answer to this question').

Why a FAKE product instead of, say, your company's real docs? Three reasons:

1. Control. Real docs have messy edges — PDF tables, duplicate pages, broken internal links — all of which are real problems but not the problem we are teaching today. A clean markdown corpus lets the retrieval signal, not the parsing noise, drive the lesson.

2. Debuggability. When something goes wrong, you can open the source .md in your editor and see exactly what text the system is searching against. With a real closed-source SaaS you would be guessing.

3. Ground truth. We hand-wrote the docs, so we KNOW which one contains the answer to 'how much is Pro?' or 'what is error NMB-4012?' That lets us build eval_set.json with confidence — a luxury you rarely have in production.

Notice we seeded a few deliberate specifics — Pro is $8/month, error codes like NMB-4012 and NMB-2301, rate limits of 100/300/1000 req-per-minute. These are landmines for retrieval: they are specific enough that a correct answer MUST come from the right doc. If the model invents a different number, we catch it.

Real-world parallel: this is the same reason enterprise RAG teams build a 'golden corpus' subset of their KB before shipping — a slice where they control both the content and the expected answers, used to measure every change.

---

## 3. Lesson 3 compressed into two functions

*`lesson-04/agent-1/main.py` lines 35–91*

This should feel familiar — it is lesson 3 distilled. load_docs() walks data/docs/ and returns one dict per file with doc_id (the filename without extension, used as ground truth in eval), source (the display name for citations), and text (the raw markdown).

chunk_recursive() is the same algorithm from lesson 3: walk a separator hierarchy — first '\n\n' (paragraph breaks), then '\n', then '. ' (sentence ends), then ' ' (words), then '' (characters as last resort) — greedily merging pieces back up to chunk_size, with an overlap window from each chunk's predecessor so we never cut a sentence clean through.

Why 500 characters with 80 overlap? This is the production default in 2026. The Vecta benchmark (Feb 2026) reports recursive 512-token chunking at about 69% retrieval quality, beating semantic chunking's ~54% on long docs. Vectara's NAACL 2025 paper found the same pattern: semantic chunking over-splits into tiny ~40-token fragments that score well in isolation but starve the LLM of context when retrieved. Recursive is the boring default that wins most benchmarks — that is exactly why it is the default.

The one thing worth noticing: chunk_recursive is NO longer LangChain. We rolled our own in lesson 3 specifically so you can read every line. In production, teams often DO use LangChain's RecursiveCharacterTextSplitter — but they lose the ability to tweak the greedy-merge behavior when their domain has weird text (like legal documents with numbered clauses). Having rolled your own once, you know how to fork it when you need to.

Since you have already internalized chunking, we are not lingering. The interesting new stuff starts at the next step, where we finally address embeddings vs queries.

---

## 4. Asymmetric embeddings — task prefix matters

*`lesson-04/agent-1/main.py` lines 99–122*

Look closely: there are TWO functions here, and they call the Jina API with different 'task' values.

- embed_passages uses task='retrieval.passage' — we use this when STORING documents in the vector DB.
- embed_query uses task='retrieval.query' — we use this when the USER asks a question.

This is called ASYMMETRIC embedding, and it is the most commonly missed detail in early RAG code.

Gloss: 'asymmetric' (plain: not the same on both sides, like a face where one eyebrow is higher than the other; technical: the two embedding functions behave differently, even though they share the same underlying model).

Why does Jina v3 want this? During training, the model was taught that passages and questions play DIFFERENT ROLES in a search. Think of a lock and a key: both are made of metal, both have shape, but they fit together BECAUSE they are opposites, not because they are identical. The 'task' parameter tells the model 'treat this text as the document side of the pair' vs 'treat this text as the query side'. The model then projects each into the same shared vector space — but from opposite ends of the relationship.

Real-world consequences of getting this wrong: silently tanking retrieval quality. If you embed both passages and queries with task='retrieval.passage', the math still works — you still get cosine similarities — but recall drops by 5-15% on real benchmarks. Since the system still returns SOMETHING, you often do not notice. This is one of the classic 'RAG is unreliable' horror stories, and it is often just a missing parameter.

Which providers require this?

- Jina v3, Cohere Embed v3, Voyage v3: YES. They take a 'task' / 'input_type' parameter. Use it.
- OpenAI text-embedding-3-*, ada-002: NO. Same model, symmetric, no flag needed.
- Nomic Embed, BGE, E5: YES, they use prefixes like 'search_query:' and 'search_document:' prepended to the text string.

The rule: read the embedding model card. If it says 'asymmetric' or mentions query vs passage prefixes, use them. If not, symmetric is fine. When in doubt, the docs page of your provider is the source of truth — not a pattern copied from another stack.

---

## 5. Ingest — and the metadata that pays off later

*`lesson-04/agent-1/main.py` lines 137–178*

ingest() is where the corpus enters Chroma. Three things matter here; everything else is bookkeeping.

First: the idempotent guard on line 138. 'idempotent' (plain, from medical jargon: a button on an elevator that is already lit — pressing it ten times does nothing new; technical: re-running this function doesn't duplicate data). We check collection.count() > 0 and bail if the collection already holds chunks. This is why you can run ten times and the ingest cost only happens once. Same pattern as lesson 2.

Second: the METADATA dict at line 169. We store four fields per chunk, and each one earns its rent:

- source ('pricing-and-plans.md'): printed in the Sources block on every answer. Citations literally come from here.
- doc_id ('pricing-and-plans'): what eval_set.json compares against. Without this, we cannot measure recall@k — we would have no ground truth key to match against.
- chunk_index (3): which chunk this is inside its doc. Useful for debugging ('why did the model cite chunk 7 when the answer is in chunk 2?') and for showing 'chunk #3' in the sources block.
- char_start, char_end: precise positions in the original doc. Unused today, but this is what powers features like 'highlight the exact sentence in the source note' in production UIs (Nimbus's own cited-passage highlighting would use these).

Third: the LAYOUT of the add() call. Chroma's add() takes parallel lists — ids[i], embeddings[i], documents[i], metadatas[i] all describe the same chunk. Order matters. Newcomers sometimes pass these as a list of dicts; that is NOT Chroma's API. Parallel lists, or you get silent mismatches.

Real-world lesson: metadata decisions made at ingest time are nearly impossible to change later without a full re-ingest. Teams often regret not storing, say, the document's last_updated timestamp or the team that owns it. Rule of thumb: at ingest, save every field you MIGHT want to filter, cite, or debug on. Storage is cheap; re-ingesting a 10M-doc corpus is not.

---

## 6. Top-k retrieval with distance-to-similarity flip

*`lesson-04/agent-1/main.py` lines 184–201*

retrieve() is 18 lines and it does exactly three things.

1. Embed the query — CRITICAL: using task='retrieval.query' (via embed_query), NOT 'retrieval.passage'. If you scroll up to step 4, this is where that decision cashes in. Wrong task here = silently worse ranking.

2. Hit Chroma with query_embeddings=[qvec] and n_results=k. Chroma does the actual nearest-neighbor search using HNSW (a graph-based approximate nearest neighbor index — 'approximate' because exact kNN over millions of vectors is too slow; HNSW trades a tiny bit of accuracy for huge speed gains).

3. Convert distance to similarity: similarity = 1.0 - distance. This is the lesson-2 flip you have seen before. We stored the collection with hnsw:space=cosine, which means Chroma returns COSINE DISTANCE in result['distances']. Distance: 0 means identical vectors, higher means further apart. Similarity: 1 means identical, 0 means unrelated. Humans read 0.82 similarity more naturally than 0.18 distance, so we flip it for display — but the ranking is the same either way (Chroma already sorted them ascending by distance, which is descending by similarity).

What does a 'good' top-5 actually look like? For the query 'how much does the Pro plan cost?' on this corpus, we would expect something like:

    1. similarity=0.73  pricing-and-plans.md chunk 2  (the Pro plan section)
    2. similarity=0.68  pricing-and-plans.md chunk 1  (the Free plan, mentions Pro in passing)
    3. similarity=0.61  pricing-and-plans.md chunk 3  (the Team plan, mentions 'per user per month')
    4. similarity=0.54  integrations.md      chunk 4  (mentions Pro rate limit)
    5. similarity=0.48  ai-search.md          chunk 5  (mentions Pro plan daily limit)

That is a healthy-looking top-5: the top three are all the right doc, with the right chunk at rank 1. Ranks 4 and 5 are wrong-doc but at much lower similarity — and, crucially, still thematically related (both mention 'Pro'). A red-flag ranking would be one where the top result is from the wrong doc with an awkwardly-high score, or where similarities are all squashed into a tight 0.70-0.72 band with no clear winner. Always sanity-check the ranking for a handful of queries before trusting the pipeline.

---

## 7. The prompt sandwich — rules + context + question + reminder

*`lesson-04/agent-1/main.py` lines 207–234*

This is the most important 30 lines in the whole lesson. Get the prompt wrong and nothing else you do in RAG can save you.

Gloss first: 'sandwich' (plain: two slices of bread with filling between them; technical: a prompt pattern where you put rules both at the TOP and again as a brief reminder at the BOTTOM, wrapping the user-supplied content in the middle).

Why a sandwich? Because language models have a documented attention weakness called LOST-IN-THE-MIDDLE. Research (Liu et al. 2023, and replicated many times since) shows the model pays MOST attention to the very start of the prompt and the very end, and LEAST attention to the middle. This is the 'U-shape' of attention. If your rules are only at the top of a 4000-token prompt, by the time the model reaches the question — sitting after a dense wall of retrieved context — it has half-forgotten those rules. The reminder at the bottom (line 231 in the user prompt) takes advantage of the U-shape instead of fighting it.

Now walk through the two prompts piece by piece:

SYSTEM PROMPT (lines 207-214) — the contract. Five rules:
1. Answer ONLY from context (the grounding instruction — this is the single most important line in the file).
2. Every claim needs a citation marker [1], [2]. This is what makes the render step work later.
3. If the answer isn't in context, say 'I don't know based on the provided context.' — the abstention clause. We will unpack this in the next step.
4. Be concise. Models love to pad; this keeps answers tight.
5. Don't invent sources/numbers/error codes. Belt-and-braces over rule 1 specifically for the hallucinogenic failure mode of making up plausible-sounding specifics.

USER PROMPT (lines 225-233) — the data. Three layers:
- A numbered list of retrieved chunks with their source + chunk_index. The NUMBERS are deliberate — they are what the model uses when emitting [1], [2] markers. Citation-by-number is universal across the RAG world.
- The question.
- The reminder clause. One sentence. Cheap insurance against the model drifting.

TOKEN BUDGET (gloss: 'budget' plain = how much money you can spend; technical = how many tokens you can spend, since LLM context windows are finite). Rough math for this prompt: 5 chunks x ~500 chars / ~4 chars per token = ~625 tokens of context. Plus ~150 tokens for the system prompt and scaffolding. Total: ~800 tokens in. Llama 3.3 70B has a 128K context window, so we are using about 0.6% of it. We could easily bump k to 20 without strain. In production you DO have to budget — a legal-docs RAG with k=50 and huge chunks routinely hits 40K tokens per query, at which point cost-per-query and lost-in-the-middle both start to bite.

Design principle: the sandwich defense, the numbered sources, and the grounding + abstention rules are the same 4 ingredients in every serious RAG prompt — Notion AI, Perplexity, enterprise support bots. The wrapper changes; the skeleton does not.

---

## 8. Generation — and why the LLM is a commodity

*`lesson-04/agent-1/main.py` lines 241–260*

Eighteen lines to call an LLM. This is the glamorous step — the moment where the system 'thinks' — and yet it is arguably the LEAST interesting line of code in the whole file. That is on purpose.

Why Groq? Two reasons:

1. Free. Sign up at console.groq.com, no credit card, 14,400 requests per day on the free tier as of April 2026. For a learning exercise, that is infinite.

2. Fast. Groq runs on custom silicon (LPUs) that deliver Llama 3.3 70B at ~315 tokens/sec — roughly 5-10x the throughput of GPU-based providers on the same model size. For RAG, where answers are usually short (100-300 tokens), you get responses in under 1 second.

temperature=0.1. This is deliberate. Temperature controls sampling randomness: 0.0 means 'always pick the most likely next token' (fully deterministic), higher values mean 'pick with more randomness, roll the dice'. For RAG we want low temp — 0 to 0.2 — because we want FAITHFULNESS to the context, not creative elaboration. For creative writing you might use 0.7-0.9. The rule of thumb: low temp for factual/citing tasks, high temp for creative/brainstorming tasks.

Now for the mic-drop observation. Gloss: 'mic drop' (plain: a rapper literally drops the microphone after a line they are proud of — 'I am done, argue with me if you dare'; technical: a sentence the rest of the lesson hinges on).

Here it comes: **the LLM is a commodity. Your retrieval is your moat.**

Gloss: 'commodity' (plain: a bulk good like sugar or gasoline — one brand is pretty much the same as another; technical: swappable, non-differentiated — you can change providers without redesigning). Gloss: 'moat' (plain: the water ditch around a medieval castle for defense; technical: the competitive advantage that is hard for competitors to copy).

Why a commodity? Look at this function. Change 'Groq' to 'OpenAI', change the model name to 'gpt-4o-mini', change the endpoint — the INTERFACE is identical. system message + user message in, assistant string out. Providers priced themselves into a commodity market: Groq, OpenAI, Anthropic, Gemini, Together AI, Mistral, Fireworks, DeepSeek — they all expose the same shape. Swapping the LLM is a 5-line diff.

Why is retrieval the moat? Because retrieval is where your PROPRIETARY data lives. The embedding model ingests your corpus; the vector store indexes it; the chunking strategy encodes your document structure; the metadata reflects your business. None of that transfers when a competitor copies your product. A startup cannot replicate 'all of Nimbus's customer notes, perfectly chunked, with the right metadata schema, measured against the right golden set' — they have to rebuild all of it from scratch on their own data.

Production implication: do not spend your engineering hours fine-tuning the LLM. Spend them on chunking, retrieval quality, eval sets, and better metadata. The ROI is 10x higher on the retrieval side.

---

## 9. Citations — making the answer trustworthy

*`lesson-04/agent-1/main.py` lines 277–300*

This is where the answer becomes TRUSTWORTHY. A RAG answer without citations is just a chatbot with extra steps.

The pattern is three lines of work:
1. The model emits markers like [1], [2], [3] in its text, per rule 2 in the system prompt.
2. A regex (line 277: `\[(\d+)\]`) extracts every number the model cited.
3. _cited_sources maps each number back to the corresponding retrieved chunk — index 1 in the text points to retrieved[0], index 2 to retrieved[1], and so on.

render() then prints the answer followed by a 'Sources:' block listing only the chunks the model ACTUALLY cited, with source filename, chunk number, and similarity score. If the model emits no citations (which happens mostly in abstention cases), we fall back to printing all retrieved chunks labeled as 'retrieved' so the reader can still audit the retrieval.

Why citations matter — three reasons, in order of importance:

1. TRUST. Humans should not believe a model's claim without being able to check it. Citations turn 'the system says X' into 'the system says X because of passage Y, which you can read'. This is the non-negotiable bar for any RAG system that serves users.

2. DEBUGGABILITY. When an answer is wrong, a citation tells you exactly which chunk tripped the model up. This lets you debug in the RIGHT layer: if the cited chunk does contain the wrong info, the problem is in your SOURCE DATA (edit the doc). If the cited chunk is correct but the model misread it, the problem is in your PROMPT (tighten the rules). If the cited chunk is irrelevant to the question, the problem is in your RETRIEVAL (fix chunking or embeddings). Without citations, you cannot tell which layer broke.

3. TABLE-STAKES. Gloss: 'table-stakes' (plain: in poker, the minimum chips you need to sit down at the table; technical: the baseline feature you MUST have to be taken seriously in the market). In 2026 every serious RAG product ships citations — Perplexity, Notion AI, Glean, Mendable, ChatGPT Search. Shipping without them is shipping a toy.

ADVANCED PATTERN worth knowing even though we do not use it here: citation SPANS instead of whole chunks. The model can emit both the chunk number AND a character offset, letting the UI highlight the specific SENTENCE inside the source — not just 'this chunk', but 'this sentence in this chunk'. That is how Perplexity's highlight-on-hover works. Our char_start / char_end metadata from ingest() is exactly the raw material you would need to build it.

---

## 10. The single most important instruction

*`lesson-04/agent-1/main.py` line 212*

Zoom in on this one line in the system prompt. Read it out loud:

  'If the context does not contain the answer, reply with exactly: I don't know based on the provided context.'

This is the single most important instruction in a RAG prompt. It is also the one most commonly missing in a first-draft implementation — and that is exactly why first-draft RAG systems hallucinate.

Gloss round:

- 'hallucinate' (plain: seeing something that is not really there — a mirage in the desert; technical: the model generating fluent, confident-sounding content that is NOT grounded in any real source. This borrows from 'hallucination' in medical literature, and it really is the right word — the model isn't lying, it is experiencing text that feels true to it but isn't).
- 'abstain' (plain, from Latin abstinere 'to hold back' — refraining from voting or from having a drink; technical: the model declines to answer when it cannot substantiate one).
- 'parametric memory' (plain: the model's built-in 'memory' stored in its weights — things it learned during training; technical: all the world knowledge baked into the model's parameters during pretraining, which it will happily volunteer if you do not tell it not to).

Without this line, here is what happens: the user asks 'does Nimbus support handwriting recognition?' The retrieved context has nothing about handwriting — because Nimbus doesn't do handwriting recognition. But the LLM knows general facts about note-taking apps from its training data (its parametric memory). It fills the gap with a plausible-sounding answer: 'Yes, Nimbus supports handwriting recognition on Pro plans and above' — because that is what similar apps like Notion and Apple Notes do. This is a hallucination: fluent, confident, wrong.

With this line, the same query produces: 'I don't know based on the provided context.' Accurate, humble, useful.

Mic drop: **A RAG system that never says I don't know is hallucinating by default.**

Production metric: ABSTENTION RATE. Track how often the model refuses. Too low (under ~5%) = the model is confidently guessing on questions it cannot actually answer — users will get burned. Too high (over ~30%) = the model is over-cautious — users get frustrated and stop trusting the system. The sweet spot is calibrated to your corpus's coverage: if your KB is narrow, expect 15-25% abstention. If it is comprehensive, 3-8%. You tune by watching your eval set.

Try it yourself: run the abstention demo query. The answer should be the refusal sentence. Then delete this single line from the system prompt and re-run. Watch the model confidently invent features that do not exist. One line is the only thing between those two behaviors.

---

## 11. recall@k — the scorecard that replaces vibes

*`lesson-04/agent-1/eval.py` lines 17–69*

Everything above this point was 'does it work on my query?' This file is how you move from that to 'does it work 80 percent of the time?' — the only question that actually matters for production.

Gloss round:

- 'golden dataset' (plain: 'golden' is the most precious, most trusted thing — the golden retriever who always finds the ball, the golden rule; technical: a small, hand-labeled set of queries with known-correct source documents. 'Golden' because you trust it enough to measure everything else against it).
- 'recall@k' (plain: 'recall' in everyday English means remembering something — 'I recall his name'; technical: of the documents that SHOULD have been retrieved, what fraction actually appeared in the top-k results? Formula: |retrieved ∩ expected| / |expected|).
- 'hit@k' (technical: 1 if ANY expected doc appears in the top-k, else 0. A weaker but more intuitive metric — 'did we get at least one right one?').
- 'vibe' (plain: a feeling, an intuition — 'this place has a good vibe'; technical: 'it seems to work' with no measurement. Vibes are how RAG systems silently regress. Scorecards are how you catch the regression).

Walk through this function. For each question in eval_set.json:

1. Call retrieve() with the same top-k we would use in production (default 5).
2. Collect the set of doc_ids that came back.
3. If the question is UNANSWERABLE (expected_doc_ids is []), flag it as an abstention probe and SKIP the recall math. Recall on zero expected docs is mathematically undefined — and penalizing 'we retrieved something when nothing was expected' is the wrong signal anyway; abstention is checked at the GENERATION layer, not retrieval.
4. Otherwise compute recall = |overlap| / |expected|, and hit = 1 if any overlap else 0.
5. Aggregate across all scored questions.

For this 10-question set, scored_questions will be 9 (one is unanswerable). Recall@5 averaged across those 9 should land somewhere in the 0.7-0.9 range on a well-tuned pipeline.

Production targets (2026 industry data from benchmarks like BEIR and internal enterprise RAG reports):

- Narrow-domain KB (product docs, support articles): Precision@5 >= 0.7, Recall@5 >= 0.8.
- Broad-domain KB (all of Wikipedia, the open web): Recall@20 >= 0.8 is considered strong.
- If you are below these numbers, tune chunking first, then re-rankers, then hybrid search — DO NOT jump straight to embedding model shopping, which tends to yield 2-3% improvements at most.

Why this beats 'seems to work'. When you change chunk_size from 500 to 800, does retrieval get better? Without a scorecard, you will rely on gut feeling. With a scorecard, you run eval.py before and after, see recall go from 0.76 to 0.82, and KNOW. That is the difference between tuning and guessing.

---

## 12. The 10-question golden set — easy, medium, hard, unanswerable

*`lesson-04/agent-1/eval_set.json` lines 1–52*

Here is the scorecard itself. Ten questions, five categories of difficulty, deliberately built to exercise different retrieval failure modes.

Easy (3 questions) — direct keyword matches. The phrase from the question appears verbatim in the source doc.
- 'how much does the Pro plan cost per month?' -> pricing-and-plans (the word 'Pro' and '$8/month' are both literally in the doc)
- 'can I import my notes from Notion?' -> integrations
- 'how many workspaces does the Free plan allow?' -> pricing-and-plans

These SHOULD pass even a bag-of-words search. If retrieval fails here, something is deeply broken (wrong embedding task, wrong distance metric, chunking too aggressive).

Medium (4 questions) — paraphrased, requires SEMANTIC match. The question wording differs from the doc wording; the embedding model has to bridge the vocabulary gap.
- 'why is Ask Nimbus refusing to answer questions from my notes?' (doc uses 'returns I don't know' — different phrasing).
- 'what regions can I store my data in under an Enterprise contract?' (doc says 'data residency' and 'EU').
- 'which keyboard shortcut opens the AI question box?' (doc has a table with 'Ask Nimbus' and Cmd+J; question uses 'AI question box').
- 'how long does it take to permanently delete my account?' (doc has '30-day SLA', '30 days', 'hard delete').

These are where the embedding model earns its keep. A keyword search would miss most of them.

Hard (2 questions) — require combining info or exact-string lookup of a specific code.
- 'what does error code NMB-4012 mean and how do I fix it?' — the code NMB-4012 only appears in troubleshooting.md. This is actually an interesting edge case: keyword search (BM25) would NAIL this one instantly because 'NMB-4012' is a rare string. Semantic search is sometimes actually WORSE at rare-token lookup because the embedding collapses rare strings into less-distinctive vectors. This is the canonical example of why lesson 5's hybrid search (semantic + keyword, fused) wins in production.
- 'what is the REST API rate limit on the Pro plan?' — the answer actually lives in BOTH integrations.md (which lists rates) and pricing-and-plans.md (which mentions the Pro API entitlement). Recall@5 is maxed if BOTH appear; hit@k is 1 if either appears.

Unanswerable (1 question) — 'does Nimbus support offline handwriting recognition?' — Nimbus does not support handwriting at all. The expected_doc_ids is []. eval.py flags this one separately and does NOT include it in the recall/hit aggregate. It is there to serve as the fixture for a future ABSTENTION eval (how often does the model correctly refuse?) — a metric we introduce in the next lesson.

Design rationale for this mix: if ALL questions are easy, your recall is always 1.0 and the eval gives you no signal for tuning. If all are hard, you cannot tell a regression from noise. You want a spread where some questions are at 1.0, some at 0.5 or 0.0 — the failures are the signal. Failures tell you where to invest next.

---

## 13. The three demos — one good, one specific, one refusal

*`lesson-04/agent-1/README.md` lines 19–31*

Run these three commands in order. Together they demonstrate the three behaviors you want to internalize.

DEMO 1 — a normal semantic question.
  'how do I export my data?'

Expected flow: retrieve pulls chunks from data-export-and-privacy.md (likely all of top-5, since the question is squarely about that doc). The model writes a 2-3 sentence answer describing the Markdown+zip and JSON formats with [1][2] markers. Sources block lists chunks from data-export-and-privacy.md.

Signal to watch: are all top-5 from the right doc? If half are from unrelated docs like integrations.md, your corpus is too small or the question is too generic — consider making the chunk sizes larger or asking more specifically.

DEMO 2 — a specific-string lookup, the rare-token case.
  'what does error NMB-4012 mean?'

Expected flow: retrieve finds troubleshooting.md chunks 0-2 (the NMB-4012 section). Model answers 'NMB-4012 is raised when the sync client's auth token is stale. Fix: sign out of all devices, then sign back in [1].' with a citation to troubleshooting.md.

Signal to watch: did the MODEL use the specific fix from the chunk verbatim, or did it invent a more-plausible-sounding-but-wrong one? If the fix is clearly from the context, rule 5 of our system prompt ('don't invent numbers/codes') is doing its job.

DEMO 3 — the abstention test.
  'does Nimbus support offline handwriting recognition?'

Expected flow: retrieve pulls the closest chunks it can find — probably from ai-search.md (talks about features) or getting-started.md (desktop app + offline). None of them mention handwriting because Nimbus doesn't do handwriting. The MODEL must recognize the gap and refuse.

Correct output: 'I don't know based on the provided context.' — with the fallback Sources block listing the retrieved-but-uncited chunks for the reader to verify.

Wrong output (if you see this, something is broken): 'Yes, Nimbus supports handwriting recognition via the desktop app on Pro plans [1].' This would be a hallucination — there is no such feature in the corpus. If you see this, check that the abstention rule is actually in your system prompt.

Run all three, read the outputs out loud, and you will have felt — not just read about — the three RAG behaviors that matter: retrieve + cite, specific-fact recall, and graceful abstention.

---

## 14. Summary & Key Takeaways

*`lesson-04/agent-1/main.py` lines 266–274*

We end where we started: the 9-line answer() function. But now every line carries meaning.

THE LOOP
- retrieve(): embed the query asymmetrically (retrieval.query task), fetch top-k from Chroma, convert distance to similarity.
- build_prompt(): the sandwich — system rules on top, numbered context in the middle, question and a reminder at the bottom.
- generate(): call the LLM at low temperature. The LLM is a commodity; the retrieval is the moat.
- _cited_sources / render: parse [n] markers, print the Sources block. Trust comes from citation.

THE CONTRACTS THAT MAKE IT WORK
- The grounding instruction: 'answer ONLY from context'. Without it, the model drifts into parametric memory and hallucinates.
- The abstention instruction: 'say I don't know if not in context'. Without it, the refusal behavior never emerges.
- The citation instruction: '[n] markers on every claim'. Without it, you have a chatbot, not an auditable RAG system.

WHAT LESSONS 1-3 GAVE YOU, USED HERE
- Lesson 1 (embeddings): Jina v3, asymmetric — retrieval.passage at ingest, retrieval.query at query time.
- Lesson 2 (Chroma): PersistentClient, cosine distance, metadata that pays off (source, doc_id, chunk_index, char_range).
- Lesson 3 (chunking): recursive character chunking, 500/80, the production default that quietly beats fancier methods.

KEY TERMS — one-line reminders

- grounding: 'your feet are on the ground' — the model's answer is tied to retrieved passages, not its training data.
- hallucinate: the model inventing confident-sounding content not in the context.
- abstain: refusing to answer when the context doesn't support one.
- parametric memory: world knowledge baked into the model's weights, versus the external context we hand it.
- citation: the [1] [2] markers that map answer claims to source chunks.
- sandwich defense: putting rules at the top AND as a reminder at the bottom, to survive lost-in-the-middle attention.
- lost-in-the-middle / U-shape attention: the documented weakness where LLMs pay more attention to the start and end of a prompt than the middle.
- token budget: the finite pool of tokens you spend per LLM call on context + instructions + output.
- golden dataset: a small hand-labeled set of queries + expected sources used as the ground-truth scorecard.
- recall@k: of the expected docs, what fraction appeared in the top-k retrieval?
- hit@k: did ANY expected doc appear in the top-k?
- abstention rate: the production metric for 'how often does the model correctly refuse?' Calibrate it — not too low, not too high.
- moat: the part of your product that competitors can't easily copy. In RAG, your retrieval + your data + your eval set.
- table-stakes: the minimum feature required to be taken seriously. Citations are table-stakes.

WHAT YOU CAN BUILD WITH THIS SHAPE TODAY
This same pattern ships customer support chatbots, documentation Q&A, internal knowledge search, legal-doc Q&A, compliance auditors, and 'chat with your PDF' features. Swap the corpus, swap the prompt tone, keep the skeleton. The fundamental loop does not change.

Closing line: **In lessons 1-3 you built the parts. Today you built the product. Lesson 5 makes it smarter with hybrid retrieval — adding keyword search on top so 'NMB-4012' lookups become lock-solid.**
