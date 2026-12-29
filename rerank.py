"""Score passages against a query with a cross-encoder (fastembed, ONNX, CPU).

Runs on the CPU so that it does not compete with Ollama for GPU memory. If fastembed or the model
is unavailable, score() returns None and query.py uses maximal marginal relevance (MMR) instead.
"""
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from config import RERANK_MODEL

_UNAVAILABLE = False


@lru_cache(maxsize=1)
def _model():
    from fastembed.rerank.cross_encoder import TextCrossEncoder
    return TextCrossEncoder(model_name=RERANK_MODEL)


def score(query: str, passages: list[str]) -> list[float] | None:
    """Return a relevance score per passage (higher is more relevant), or None if unavailable."""
    global _UNAVAILABLE
    if _UNAVAILABLE or not passages:
        return None
    try:
        return list(_model().rerank(query, passages))
    except Exception as exc:  # missing library, failed model download, or runtime error
        _UNAVAILABLE = True
        print(f"    [rerank unavailable, falling back to MMR: {exc}]", file=sys.stderr)
        return None
