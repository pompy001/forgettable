"""Abstract retriever interface."""

from __future__ import annotations

from abc import ABC, abstractmethod


class AbstractRetriever(ABC):
    """
    Pluggable retrieval scorer.

    Implement this to add sentence-transformers, OpenAI embeddings,
    BM25, or any other similarity measure.
    """

    @abstractmethod
    def score(self, query: str, content: str) -> float:
        """
        Return a relevance score in [0, 1] between query and memory content.
        Higher = more relevant.
        """
