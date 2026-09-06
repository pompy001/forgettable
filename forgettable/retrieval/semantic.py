"""Semantic retriever — embedding cosine similarity via sentence-transformers."""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence

from forgettable.retrieval.base import AbstractRetriever

Encoder = Callable[[Sequence[str]], Sequence[Sequence[float]]]


def _load_sentence_transformer(model_name: str) -> Optional[Encoder]:
    """Build an encoder from sentence-transformers, or None if it isn't installed."""
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return None
    model = SentenceTransformer(model_name)
    return lambda texts: [list(v) for v in model.encode(list(texts))]


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity clamped to [0, 1]. Anti-correlated text is not 'relevant'."""
    dot = sum(x * y for x, y in zip(a, b))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    if norm == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / norm))


class SemanticRetriever(AbstractRetriever):
    """
    Embedding-based relevance scorer.

    Finds meaning-level matches that KeywordRetriever misses ("car" ↔ "automobile").
    Requires sentence-transformers:

        pip install forgettable[semantic]

        from forgettable.retrieval.semantic import SemanticRetriever
        mem = Memory(retriever=SemanticRetriever())

    Pass `encoder` to supply your own embedding function — any callable taking a
    sequence of strings and returning a sequence of vectors (OpenAI, Cohere, a stub
    in tests). Embeddings are cached per text for the retriever's lifetime.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        encoder: Optional[Encoder] = None,
    ) -> None:
        if encoder is None:
            encoder = _load_sentence_transformer(model_name)
            if encoder is None:
                raise ImportError(
                    "SemanticRetriever requires sentence-transformers. "
                    "Install it with:  pip install forgettable[semantic]\n"
                    "Or pass your own encoder:  SemanticRetriever(encoder=my_embed_fn)"
                )
        self._encoder: Encoder = encoder
        self._cache: Dict[str, List[float]] = {}

    def _embed(self, text: str) -> List[float]:
        if text not in self._cache:
            self._cache[text] = list(self._encoder([text])[0])
        return self._cache[text]

    def score(self, query: str, content: str) -> float:
        """Cosine similarity between query and content embeddings, in [0, 1]."""
        if not query.strip() or not content.strip():
            return 0.0
        return _cosine(self._embed(query), self._embed(content))

    def __repr__(self) -> str:
        return f"SemanticRetriever(cached={len(self._cache)})"
