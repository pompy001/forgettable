"""Keyword retriever — Jaccard overlap, zero dependencies."""

from __future__ import annotations

import re

from forgettable.retrieval.base import AbstractRetriever

# Common English stop words to exclude from overlap scoring
_STOP_WORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to",
    "for", "of", "with", "by", "from", "is", "are", "was", "were",
    "be", "been", "being", "have", "has", "had", "do", "does", "did",
    "will", "would", "could", "should", "may", "might", "shall", "can",
    "this", "that", "these", "those", "i", "you", "he", "she", "it",
    "we", "they", "my", "your", "his", "her", "its", "our", "their",
}


def _tokenize(text: str) -> set:
    tokens = re.sub(r"[^\w\s]", "", text.lower()).split()
    return {t for t in tokens if t not in _STOP_WORDS and len(t) > 1}


class KeywordRetriever(AbstractRetriever):
    """
    Jaccard word-overlap retriever.

    Zero dependencies. Works well for short memories (< 100 words).
    For long documents or semantic similarity, use SemanticRetriever
    (requires sentence-transformers):

        pip install forgettable[semantic]
        from forgettable.retrieval.semantic import SemanticRetriever
    """

    def score(self, query: str, content: str) -> float:
        q_tokens = _tokenize(query)
        c_tokens = _tokenize(content)
        if not q_tokens or not c_tokens:
            return 0.0
        intersection = q_tokens & c_tokens
        union = q_tokens | c_tokens
        jaccard = len(intersection) / len(union)
        # Bonus: if all query tokens appear in content → boost precision
        precision = len(intersection) / len(q_tokens) if q_tokens else 0.0
        return round(0.6 * jaccard + 0.4 * precision, 4)
