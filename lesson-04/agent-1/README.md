# Lesson 4 — Retrieval + Generation

Your first full RAG loop. Ingests a small fake SaaS documentation corpus (Nimbus), retrieves with Jina v3 + Chroma, generates answers with Groq, prints citations, and refuses to answer when the context does not support it.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env
# fill in .env:
#   JINA_API_KEY=...   (from jina.ai)
#   GROQ_API_KEY=...   (free, from console.groq.com, no credit card)
```

## Run

```bash
# a plan question (one-doc answer)
python main.py "how do I export my data?"

# a specific error-code lookup
python main.py "what does error NMB-4012 mean?"

# an unanswerable question — the model should refuse
python main.py "does Nimbus support offline handwriting recognition?"
```

Flags:

- `--k INT` — change top-k (default 5).
- `--show-context` — print the retrieved chunks before the answer.

## Eval

```bash
python eval.py              # recall@5 + hit@5 on the 10-question golden set
python eval.py --k 10       # same metrics at a larger retrieval window
```

The golden set lives in `eval_set.json`. Each entry lists the query and the doc IDs that should appear in the top-k retrieval; the unanswerable question has an empty `expected_doc_ids` and is flagged separately (not counted in recall).

## Expected output shape

The pricing query produces something like:

```
The Pro plan is $8 per user per month when billed monthly [1].

Sources (cited):
  [1] pricing-and-plans.md (chunk #2, similarity=0.74)
```

The unanswerable query produces:

```
I don't know based on the provided context.

Sources (retrieved (no inline citations emitted)):
  [1] ai-search.md ...
  [2] ai-search.md ...
```

## File map

- `main.py` — the RAG loop (load, chunk, embed, ingest, retrieve, prompt, generate, cite).
- `eval.py` — recall@k + hit@k over the golden set.
- `eval_set.json` — 10 questions with expected source docs.
- `data/docs/*.md` — 6 Nimbus documentation pages (the corpus).
