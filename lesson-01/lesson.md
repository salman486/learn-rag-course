# Lesson 1 · Embeddings — Teaching Machines to Compare Meaning

## Tour 1: Embeddings — Teaching Machines to Compare Meaning

### Intro

Welcome to Lesson 1. You're about to meet the single most important building block of retrieval-augmented generation (RAG): the embedding.

Here's the intuition first. Imagine a giant map where every piece of text — a word, a sentence, a whole movie plot — gets a precise location. On this map, 'a heist in space' lands near Ocean's Eleven and The Martian, but far away from a documentary about penguins. That's what an embedding is: a way to place text on a meaning map so that similar meanings end up near each other. Technically, those 'coordinates' are just a long list of numbers — usually several hundred or a few thousand of them.

This tour walks through a tiny Python script that embeds 8 movie plots and ranks them by how close each one is to the query 'a heist in space' — based entirely on meaning, not keyword overlap. Along the way you'll learn what an embedding actually is, why cosine similarity is the standard way to compare them, and a recent technique called Matryoshka truncation that lets you shrink embeddings 2x with almost no quality loss.

Heads-up on providers: the code ships with TWO versions of the `embed()` function. The Jina version is live (free tier, 10M tokens on signup, no credit card). The OpenAI version is kept commented just below it, so you can see how the exact same concept maps to two different providers. Concepts are identical; the shape of the call differs.

After you finish reading, clone this folder, run 'pip install -r requirements.txt', set your JINA_API_KEY, and 'python3 main.py'. Watching the ranked output while you read the tour is where the real learning happens.

Click 'Next' when ready to dig in.

---

### 1. The imports (`agent-1/main.py` lines 1–4)

These four imports are our whole toolbox.

'os' and 'sys' are Python's built-ins — we use 'os' to read the JINA_API_KEY from your environment, and 'sys' to exit cleanly if the key is missing.

'numpy' (imported as 'np' by convention) is the standard library for numerical arrays in Python. Think of it as a super-fast, batteries-included calculator for lists of numbers. Every embedding we work with is a list of 1024 floating-point numbers, and numpy lets us multiply, sum, and compare those lists in one operation instead of writing a for-loop. We'll use it in a minute for the dot product and the vector length.

'requests' is the go-to Python library for making HTTP calls. That's how we'll talk to Jina's embedding API — a single POST request sends our text over the wire, and Jina hands back the vectors. (The OpenAI path, kept commented below, uses their SDK instead — 'from openai import OpenAI' — a wrapper library that does the same HTTP work under the hood. Gloss: 'SDK' = Software Development Kit, a library that wraps an API in nice function calls.)

---

### 2. The movie plots list (`agent-1/main.py` lines 6–15)

These 8 movie plots are our 'corpus.' Gloss: 'corpus' literally means 'body' in Latin, as in 'a body of text.' In NLP (Natural Language Processing) a corpus just means any collection of text documents you're working with — could be 8 movie plots, could be 8 million customer support tickets. Same word, same idea.

Notice how deliberately varied the genres are: a stranded-astronaut survival story, a casino heist, a tear-jerker romance, a supernatural horror, a dream-heist sci-fi, a penguin documentary, a street-racing crime thriller, and a human-AI love story. This variety isn't just for flavor — it's what will make the demo convincing. When our query is 'a heist in space,' a good embedding model should rank Ocean's Eleven (heist but earthbound), The Martian (space but not a heist), and Inception (dream-heist, sci-fi feel) closer than, say, March of the Penguins.

Why only 1-2 sentences each? Because embedding models compress entire documents down to a fixed-size vector, short inputs force the model to focus on the essence of each story — which makes the meaning-map intuition easier to see.

---

### 3. The query (`agent-1/main.py` line 17)

The query is the question we're asking the meaning-map: 'find me the movies closest to this idea.' Here we've hard-coded 'a heist in space' — deliberately, because no single plot in the corpus contains both the word 'heist' AND the word 'space.' That's the whole point.

If we were doing old-school keyword search (like Ctrl+F), this query would fail: no movie plot matches both words. But with embeddings, the query gets placed on the same meaning-map as the plots, and the model understands 'space' is close to 'Mars' and 'astronaut,' and 'heist' is close to 'vault,' 'crew,' and 'steal.' The nearest plots on the map will be the ones that feel like they match the vibe.

This is the single most common 'aha' moment with embeddings — the realization that similarity has nothing to do with word overlap. It's about meaning.

Try changing this line later. 'A love story with dogs.' 'A documentary about nature's cruelty.' 'True story of a crime.' Each will re-rank the list in a way that should feel genuinely intelligent.

---

### 4. The OpenAI embed function — commented for reference (`agent-1/main.py` lines 20–29)

This block is the OpenAI version of our embed function — kept commented as a reference so you can compare two providers side by side. In a minute we'll see the active Jina version right below it.

The OpenAI shape is very familiar if you've used their chat/completions API before: you create a client ('OpenAI()' reads your API key from the environment), then call 'client.embeddings.create(model=..., input=..., dimensions=...)'. The SDK wraps the HTTP plumbing so you just get back a response object with '.data[i].embedding' for each input.

Why show it commented instead of deleting it? Because one of the most valuable insights in modern RAG is that **embedding providers are commodities**. The concept — text goes in, a vector of N numbers comes out — is identical across OpenAI, Jina, Cohere, Voyage, Gemini, and every open-source model. Only the SDK shape differs. Once you've swapped providers once, you realize you're not locked in — you're picking based on price, quality, privacy, or free-tier generosity. That reframe is worth more than any single model.

When you're ready, flip the comments: uncomment this block, comment the Jina block below, swap 'dimensions=1024' to 'dimensions=1536' in main(), export OPENAI_API_KEY instead, and the script runs identically. Same output, different vendor.

---

### 5. The Jina embed function — active (`agent-1/main.py` lines 32–45)

This is the active embed function — the one the script actually uses. It calls Jina's embeddings API with a single HTTP POST.

Let's unpack it line by line.

'requests.post(url, headers=..., json=...)' — fires off a POST request to 'https://api.jina.ai/v1/embeddings'. Gloss: POST is the HTTP method you use when you're SENDING data to a server (versus GET, which RETRIEVES data). Embeddings work via POST because you're sending potentially large text payloads up to the server.

'headers={"Authorization": f"Bearer {os.environ['JINA_API_KEY']}"}' — the 'Authorization' header is how you prove who you are to an API. 'Bearer' is a standard token scheme: 'I bear this token, please let me in.' Jina (and most modern APIs) check this header on every request.

'json={...}' — the body of the request. The 'requests' library auto-serializes this dict to JSON. We're sending three things:
  - 'model': 'jina-embeddings-v3' — Jina's current flagship text embedding model (April 2026). Outputs 1024 dims by default.
  - 'input': texts — the list of strings to embed. Batched: one request, all 9 texts (query + 8 plots) embedded together.
  - 'dimensions': the Matryoshka truncation knob. More on this in step 7.

'timeout=30' — don't wait more than 30 seconds for a response. Defensive coding; an unset timeout can hang forever if the network drops.

'response.raise_for_status()' — shorthand for 'crash with a helpful error if the API returned 4xx/5xx.' Catches auth failures, quota issues, malformed requests early.

'response.json()["data"]' — Jina returns JSON shaped like OpenAI's: {data: [{embedding: [...]}, ...]}. We iterate, pull each 'embedding' array, and wrap everything in np.array(...) so it's a clean (N, dimensions) numpy matrix ready for math.

Notice what you just did: you spoke to an embedding API without a client library at all. Just requests. This is the whole thing any SDK is doing under the hood — pretty much every embedding provider accepts this same JSON shape.

---

### 6. The `cosine_sim` function (`agent-1/main.py` lines 48–49)

This two-line function is the heart of semantic search. It answers: 'how similar are two pieces of text?'

Real-world analogy first. Imagine each embedding as an arrow starting at the origin of our meaning-map, pointing toward where that text 'lives.' Two arrows pointing in almost the same direction mean similar meaning. Two arrows pointing in opposite directions mean opposite meaning. The angle between those arrows is all we care about — not their length.

That's exactly what cosine similarity measures: the cosine of the angle between two vectors. Gloss: 'cosine' comes from trigonometry — it's a function that takes an angle and returns a number between -1 and 1. cos(0°) = 1 (same direction), cos(90°) = 0 (perpendicular, unrelated), cos(180°) = -1 (opposite direction). So the output of this function is an intuitive similarity score: 1 means 'basically the same meaning,' 0 means 'unrelated,' -1 means 'opposite.'

Now the formula: 'np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))'.

'np.dot(a, b)' is the dot product. Gloss: multiply the two vectors pair-wise and sum the results. [1, 2, 3] dot [4, 5, 6] = (1·4) + (2·5) + (3·6) = 4 + 10 + 18 = 32. One number out, no matter how long the input vectors are.

'np.linalg.norm(a)' is the vector's 'norm' — its length. Gloss: the square root of the sum of squares of its elements — literally the distance formula from high school geometry, just extended to 1024 dimensions. For [3, 4], norm = sqrt(9 + 16) = sqrt(25) = 5.

Why divide? Because the raw dot product grows with length, and we don't care about length — only direction. Dividing by both norms cancels the length out and leaves a pure angle measurement. That's it. That's the whole math of semantic similarity.

(Side note: Jina v3 returns pre-normalized vectors when you use the default 'retrieval.query' or 'retrieval.passage' task types, so for strictly retrieval-tuned embeddings you could skip the division. But this formula is always safe, and it makes your code work across any provider's embeddings — normalized or not.)

---

### 7. The first ranked loop — 1024 dims (`agent-1/main.py` lines 71–73)

Three lines, and you've just built a working semantic search engine. Let's trace what happens.

Line 71 — 'embed([QUERY] + MOVIE_PLOTS, dimensions=1024)' sends one batched request to Jina with all 9 texts: the query first, then the 8 plots. Back comes a (9, 1024) matrix — nine rows, each row a 1024-number vector representing one text's location on the meaning-map. For example, the row for 'The Martian' might start [0.021, -0.134, 0.087, ...] and end 1024 numbers later. Those numbers look random, but their relationships to the other rows encode every bit of meaning the model understood about that plot.

Line 72 — 'rank(vecs_1024[0], vecs_1024[1:])'. 'vecs_1024[0]' is the query's vector. 'vecs_1024[1:]' is the 8 plot vectors. Inside 'rank' we compute cosine_sim between the query and each plot, then sort descending. The result is a list of (plot_index, score) pairs, highest score first.

Line 73 — print it. You'll see something like '1. [score: 0.62] Inception ...' at the top, because Inception's dream-heist / sci-fi vibe is the closest match on the meaning-map to 'a heist in space,' even though it contains neither the word 'heist' nor 'space' verbatim. This is the whole magic: the ranking reflects semantic meaning, not keyword overlap. A classical Ctrl+F search wouldn't find any of these — it'd return zero results.

Cosine scores in practice for Jina v3 often sit in the 0.4–0.8 range for related text pairs (higher than OpenAI's 3-small, which lives more in 0.2–0.6) — different models, different score distributions. Don't fixate on the absolute numbers; what matters is the *ranking*.

---

### 8. Matryoshka truncation — 512 dims (`agent-1/main.py` lines 75–77)

Matryoshka — you've seen them: Russian nesting dolls, where each smaller doll fits perfectly inside a bigger one. Open the biggest doll, you find a smaller identical doll inside. Open that, another smaller doll. And so on.

Matryoshka Representation Learning (MRL) is that idea applied to embeddings. The trick: the model is trained in a special way so that the *first 512 numbers* of a 1024-dim embedding are themselves a complete, usable 512-dim embedding — the first 256 a usable 256-dim embedding, the first 64 a usable 64-dim embedding. Each 'outer doll' contains smaller working 'inner dolls.'

Why does that matter in practice? Storage and speed. If you're building a customer-support KB assistant (which is exactly where this track is headed), you might have 100,000 knowledge-base articles. Storing them as 1024-dim float32 vectors is 100,000 × 1024 × 4 bytes ≈ 400 MB. Storing them at 512 dims drops that to 200 MB — 2x smaller, 2x faster to search, and for most queries the ranking is identical.

Line 75 does this: re-embed everything with 'dimensions=512'. Jina returns the pre-truncated 512-dim version directly (and re-normalizes it, so cosine similarity still behaves correctly). Line 76 ranks, line 77 prints. When you run the script, you'll usually see the exact same top-3 results, sometimes in the exact same order.

In 2026 this isn't a Jina-only feature. The major embedding models all support Matryoshka: Jina v3, OpenAI text-embedding-3, Voyage 4, Cohere v4, Google's Gemini Embedding 2, Nomic Embed v1.5. It's the modern default.

---

### 9. Summary & Key Takeaways (`agent-1/main.py` lines 79–82)

You did it. Let's lock in what you now know.

**What an embedding is:** a function that turns a piece of text into a fixed-length list of numbers (a vector) representing its meaning. Similar meanings → nearby vectors on the meaning-map. For 'jina-embeddings-v3' that list is 1024 numbers long by default.

**How we compare them:** cosine similarity — the cosine of the angle between two vectors. Output is between -1 and 1: 1 = same direction = same meaning, 0 = perpendicular = unrelated, -1 = opposite. The formula is 'dot(a, b) / (norm(a) * norm(b))' — divide by the lengths to cancel them out and leave pure direction.

**Provider-agnostic model:** you saw this script run over Jina's API via a plain requests.post. You also saw the OpenAI SDK version commented directly above — same concept, different shape. Embedding providers are commodities in 2026: pick for price, quality, privacy, or free-tier generosity.

**Which model to reach for:**
  - 'jina-embeddings-v3' (1024 dims): free 10M tokens on signup, strong retrieval quality, Matryoshka-trained.
  - 'text-embedding-3-small' (1536 dims) / '-large' (3072 dims): OpenAI's workhorses, pay-per-use but cheap.
  - Open-source: 'BAAI/bge-m3', 'Qwen3-Embedding', 'nomic-embed-text-v1.5' — top of the leaderboards in 2026, zero cost to run locally if you have the hardware.

**Matryoshka truncation:** ask the API for a shorter vector via 'dimensions=512' (or 256, 64 ...). Storage shrinks linearly, quality drops far less than linearly. The modern default for production RAG systems storing millions of vectors.

**Why it matters:** every RAG system you'll ever build — every semantic search, every 'find similar' feature, every customer-support KB assistant (including the one this track is building toward) — sits on top of exactly this one operation: embed the query, embed the documents, compare with cosine similarity, return the top-k.

Now go play. Some experiments to try right now:

1. Change 'QUERY' to 'a love story with dogs' and re-run. What ranks first? (Hint: The Notebook has no dogs, but...)

2. Try 'true story of a crime' — watch documentary and crime-thriller entries fight for top spot.

3. Crank 'dimensions' down to 128, then 64, then 32. At what point does the ranking start breaking down?

4. Add a 9th plot to MOVIE_PLOTS — your own favorite movie — and run again to watch where it lands.

5. **Provider swap**: uncomment the OpenAI block, comment the Jina block, change dimensions=1024 to 1536, export OPENAI_API_KEY, re-run. Compare ranking positions. Small differences? Same top-3? Different scores? That's your first feel for how model choice actually affects retrieval.

When you see a weird result, that's the best time to build intuition. Poke at it, trust the meaning-map mental model, and you'll start to feel what embeddings do.
