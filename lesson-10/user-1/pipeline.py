"""Slim wrapper around lesson-09 user-1's RAG pipeline.

Production rule: never re-implement the core retrieval+answer pipeline in your
ops layer. Import it. The ops shell (cache, observe, gate) sits AROUND the
proven pipeline; if the pipeline regresses, the gate catches it — but we don't
fork the code.

Two callables exported here:
  - run(query, mode="baseline")    -> dict
  - embed_query(text)              -> list[float]

`run()` returns a flat dict because the cache + replay code want to deal with
plain dicts, not the lesson-09 PipelineResult dataclass.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).parent
LESSON_09 = HERE.parent.parent / "lesson-09" / "user-1"

# Load .env from lesson-04 (where the working keys live for this repo).
try:
    from dotenv import load_dotenv  # type: ignore
    fallback = HERE.parent.parent / "lesson-04" / "agent-1" / ".env"
    if fallback.exists():
        load_dotenv(fallback)
except ImportError:
    pass


_LESSON_09_MODULES: dict[str, object] = {}


def _load_lesson_09_module(name: str):
    """Load a lesson-09 module under a unique name so it doesn't collide with this file's `pipeline`."""
    if name in _LESSON_09_MODULES:
        return _LESSON_09_MODULES[name]
    if str(LESSON_09) not in sys.path:
        sys.path.insert(0, str(LESSON_09))
    file_path = LESSON_09 / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"lesson09_user1_{name}", file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not load lesson-09 user-1 module {name}")
    module = importlib.util.module_from_spec(spec)
    # Register under the SHORT name too so lesson-09's internal `from retrieval import ...`
    # imports succeed when chained.
    sys.modules[f"lesson09_user1_{name}"] = module
    sys.modules.setdefault(name, module)
    spec.loader.exec_module(module)
    _LESSON_09_MODULES[name] = module
    return module


def run(query: str, mode: str = "baseline") -> dict:
    """Run the full lesson-09 user-1 pipeline and return a flat dict.

    Returns: {answer, chunk_ids, contexts, latency_s}
    """
    _load_lesson_09_module("retrieval")
    pipeline_mod = _load_lesson_09_module("pipeline")

    t0 = time.perf_counter()
    result = pipeline_mod.run_pipeline(query, mode)
    total_s = time.perf_counter() - t0
    return {
        "answer": result.answer,
        "chunk_ids": list(result.chunk_ids),
        "contexts": list(result.contexts),
        "latency_s": total_s,
    }


def embed_query(text: str) -> list[float]:
    """Re-export lesson-09's Jina v3 query embed helper."""
    retrieval = _load_lesson_09_module("retrieval")
    return retrieval.embed_query(text)


def has_keys() -> bool:
    """Quick guard — used by main.py to fall back to --mock if keys aren't set."""
    return bool(os.environ.get("JINA_API_KEY") and os.environ.get("GROQ_API_KEY"))
