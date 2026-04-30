"""RAGAS over the 30-query golden set, side-by-side across the three configs.

Metrics — the four core ones:
    faithfulness        : every claim in the answer is grounded in the contexts.
    answer_relevancy    : does the answer actually address the question?
    context_precision   : are the retrieved contexts on-topic? (LLM-judged)
    context_recall      : do the contexts cover the reference answer? (needs reference)

Judge LLM = Groq llama-3.3-70b-versatile (the bigger model — claim extraction
needs reasoning quality). Answer-generation LLM is the SAME model. That is a
deliberate weakness; see tour step on circularity.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_openai import ChatOpenAI
from ragas import EvaluationDataset, evaluate
from ragas.dataset_schema import SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy, faithfulness,
)

from pipeline import VALID_CONFIGS, run_full_pipeline
from retrieval import _jina_embed


HERE = Path(__file__).parent
# Use the 10-query subset if present (faster + survives Groq free-tier daily quotas);
# fall back to the full 30-query golden set when the subset isn't there.
GOLDEN_PATH = (HERE / "data" / "golden_set_10.json")
if not GOLDEN_PATH.exists():
    GOLDEN_PATH = HERE / "data" / "golden_set.json"
EVALS_DIR = HERE / "evals"
EVALS_DIR.mkdir(exist_ok=True)


# --- Threshold targets — eval-driven dev gate -------------------------------
THRESHOLD_FAITHFULNESS = 0.85
# ----------------------------------------------------------------------------


class JinaEmbeddings(Embeddings):
    """Bridge Jina v3 to RAGAS via the langchain Embeddings interface."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return _jina_embed(texts, task="retrieval.passage")

    def embed_query(self, text: str) -> list[float]:
        return _jina_embed([text], task="retrieval.query")[0]


def load_golden() -> list[dict]:
    return json.loads(GOLDEN_PATH.read_text())


def _make_judge():
    """Groq via OpenAI-compatible endpoint.

    Judge LLM = openai/gpt-oss-120b. Two reasons:
    - Different model family from the answer generator (Llama 3.1 8B). RAGAS
      papers warn about same-family circularity — the judge agrees with itself.
      An OpenAI-family judge grading Llama-family answers breaks that loop.
    - Llama-3.3-70b free-tier TPD on Groq is 100k tokens/day — exhausted by a
      single full eval. gpt-oss-120b has its own daily bucket.
    """
    judge_llm = ChatOpenAI(
        model="openai/gpt-oss-20b",
        api_key=os.environ["GROQ_API_KEY"],
        base_url="https://api.groq.com/openai/v1",
        temperature=0.0,
        timeout=90,
        max_retries=6,
    )
    return LangchainLLMWrapper(judge_llm), LangchainEmbeddingsWrapper(JinaEmbeddings())


def collect_samples(golden: list[dict], config: str) -> tuple[list[SingleTurnSample], list[dict]]:
    """Run the pipeline for each query, generate an answer, return RAGAS samples."""
    samples: list[SingleTurnSample] = []
    rows: list[dict] = []
    n = len(golden)
    print(f"\n[{config}] running pipeline + answer gen for {n} queries...")
    t_start = time.perf_counter()

    for i, item in enumerate(golden, start=1):
        q = item["question"]
        ref = item["reference_answer"]
        try:
            r = run_full_pipeline(q, config, top_k=5)
            samples.append(SingleTurnSample(
                user_input=q,
                response=r.answer,
                retrieved_contexts=r.contexts,
                reference=ref,
            ))
            rows.append({
                "id": item["id"],
                "question": q,
                "reference": ref,
                "retrieved_chunk_ids": r.chunk_ids,
                "answer": r.answer,
                "retrieval_latency_s": r.latency_s,
            })
            print(f"  [{i:02d}/{n}] {item['id']} done — {r.latency_s * 1000:.0f} ms retrieval")
            time.sleep(0.4)  # gentle throttle — Groq free-tier RPM ceiling
        except Exception as exc:
            print(f"  [{i:02d}/{n}] {item['id']} FAILED: {exc}")
            samples.append(SingleTurnSample(
                user_input=q, response="(pipeline error)", retrieved_contexts=[], reference=ref,
            ))
            rows.append({
                "id": item["id"], "question": q, "reference": ref,
                "retrieved_chunk_ids": [], "answer": "(pipeline error)",
                "retrieval_latency_s": 0.0, "error": str(exc),
            })

    elapsed = time.perf_counter() - t_start
    print(f"[{config}] pipeline phase: {elapsed:.1f}s ({elapsed/n:.1f}s/query)")
    return samples, rows


def run_ragas(samples: list[SingleTurnSample], judge_llm, judge_emb) -> dict:
    dataset = EvaluationDataset(samples=samples)
    # 2 headline metrics — RAGAS ships four; the others (context_precision,
    # context_recall) cost 2-3x the judge tokens per query. Run them when the
    # token budget supports it; faithfulness + answer_relevancy is enough to
    # tell a config-comparison story.
    metrics = [faithfulness, answer_relevancy]
    print(f"  [ragas] judging {len(samples)} samples on {len(metrics)} metrics...")
    t0 = time.perf_counter()
    result = evaluate(
        dataset=dataset, metrics=metrics, llm=judge_llm, embeddings=judge_emb,
        show_progress=True,
    )
    print(f"  [ragas] done in {time.perf_counter() - t0:.1f}s")
    df = result.to_pandas()
    aggregates = {}
    for m in ("faithfulness", "answer_relevancy"):
        if m in df.columns:
            aggregates[m] = float(df[m].mean(skipna=True))
        else:
            aggregates[m] = float("nan")
    return {
        "aggregates": aggregates,
        "per_query": df.to_dict(orient="records"),
    }


def evaluate_config(config: str, golden: list[dict], judge_llm, judge_emb) -> dict:
    samples, rows = collect_samples(golden, config)
    ragas_out = run_ragas(samples, judge_llm, judge_emb)
    avg_latency_s = sum(r.get("retrieval_latency_s", 0.0) for r in rows) / max(1, len(rows))

    results = {
        "config": config,
        "n_queries": len(rows),
        "avg_retrieval_latency_s": avg_latency_s,
        "aggregates": ragas_out["aggregates"],
        "per_query_runs": rows,
        "per_query_metrics": ragas_out["per_query"],
    }
    out_path = EVALS_DIR / f"ragas_results_{config}.json"
    out_path.write_text(json.dumps(results, indent=2, default=str))
    print(f"[{config}] wrote {out_path.name}")
    return results


def print_table(all_results: list[dict]) -> None:
    metrics = ("faithfulness", "answer_relevancy")
    configs = [r["config"] for r in all_results]

    col_w = 24
    header = "metric".ljust(col_w) + "".join(c.ljust(col_w) for c in configs)
    print()
    print("=" * len(header))
    print(header)
    print("-" * len(header))
    for m in metrics:
        row = m.ljust(col_w)
        for r in all_results:
            v = r["aggregates"].get(m, float("nan"))
            row += f"{v:.3f}".ljust(col_w)
        print(row)
    row = "avg latency (s/query)".ljust(col_w)
    for r in all_results:
        row += f"{r['avg_retrieval_latency_s']:.2f}".ljust(col_w)
    print(row)
    print("=" * len(header))

    print("\nThreshold gate (eval-driven dev):")
    print(f"  faithfulness >= {THRESHOLD_FAITHFULNESS:.2f} required to ship")
    for r in all_results:
        f = r["aggregates"].get("faithfulness", 0.0)
        status = "PASS" if f >= THRESHOLD_FAITHFULNESS else "FAIL"
        print(f"  {r['config']:30s} faithfulness={f:.3f}  [{status}]")


def main():
    if not os.environ.get("GROQ_API_KEY") or not os.environ.get("JINA_API_KEY"):
        print("ERROR: GROQ_API_KEY and JINA_API_KEY must be set", file=sys.stderr)
        sys.exit(1)

    golden = load_golden()
    print(f"[golden] loaded {len(golden)} queries from {GOLDEN_PATH.name}")

    judge_llm, judge_emb = _make_judge()

    all_results = []
    for config in VALID_CONFIGS:
        all_results.append(evaluate_config(config, golden, judge_llm, judge_emb))

    print_table(all_results)

    summary = {
        r["config"]: {
            "aggregates": r["aggregates"],
            "avg_retrieval_latency_s": r["avg_retrieval_latency_s"],
            "n_queries": r["n_queries"],
        }
        for r in all_results
    }
    (EVALS_DIR / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[summary] wrote {EVALS_DIR / 'summary.json'}")


if __name__ == "__main__":
    main()
