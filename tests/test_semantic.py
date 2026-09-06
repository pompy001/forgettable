"""Tests for SemanticRetriever — embedding-backed relevance scoring."""

import math

import pytest

from forgettable.retrieval.keyword import KeywordRetriever


# ---------------------------------------------------------------------------
# Fake encoder: deterministic vectors, no heavy dependency.
# Lets us test the scoring contract without sentence-transformers installed.
# ---------------------------------------------------------------------------

_VECTORS = {
    "i drive a car":        [1.0, 0.0, 0.0],
    "my automobile is red": [0.98, 0.20, 0.0],   # synonym — no shared keywords
    "the weather is nice":  [0.0, 1.0, 0.0],
    "opposite":             [-1.0, 0.0, 0.0],
}


class RecordingEncoder:
    """Encoder stub that records every text it was asked to embed."""

    def __init__(self):
        self.calls = []

    def __call__(self, texts):
        self.calls.extend(texts)
        return [_VECTORS.get(t, [0.0, 0.0, 1.0]) for t in texts]


class TestImportGuard:
    def test_missing_sentence_transformers_gives_actionable_error(self, monkeypatch):
        from forgettable.retrieval import semantic

        monkeypatch.setattr(semantic, "_load_sentence_transformer", lambda name: None)
        with pytest.raises(ImportError) as exc:
            semantic.SemanticRetriever()
        assert "forgettable[semantic]" in str(exc.value)


class TestScoring:
    def test_identical_content_scores_one(self):
        from forgettable.retrieval.semantic import SemanticRetriever

        r = SemanticRetriever(encoder=RecordingEncoder())
        assert r.score("i drive a car", "i drive a car") == pytest.approx(1.0, abs=1e-6)

    def test_unrelated_content_scores_near_zero(self):
        from forgettable.retrieval.semantic import SemanticRetriever

        r = SemanticRetriever(encoder=RecordingEncoder())
        assert r.score("i drive a car", "the weather is nice") == pytest.approx(0.0, abs=1e-6)

    def test_negative_cosine_clamps_to_zero(self):
        from forgettable.retrieval.semantic import SemanticRetriever

        r = SemanticRetriever(encoder=RecordingEncoder())
        assert r.score("i drive a car", "opposite") == 0.0

    def test_empty_text_scores_zero(self):
        from forgettable.retrieval.semantic import SemanticRetriever

        r = SemanticRetriever(encoder=RecordingEncoder())
        assert r.score("", "i drive a car") == 0.0


class TestValueOverKeyword:
    def test_finds_synonym_that_keyword_retriever_misses(self):
        """The whole reason this class exists: no shared words, same meaning."""
        from forgettable.retrieval.semantic import SemanticRetriever

        query, content = "i drive a car", "my automobile is red"

        assert KeywordRetriever().score(query, content) == 0.0
        assert SemanticRetriever(encoder=RecordingEncoder()).score(query, content) > 0.9


class TestCaching:
    def test_each_text_embedded_once(self):
        from forgettable.retrieval.semantic import SemanticRetriever

        enc = RecordingEncoder()
        r = SemanticRetriever(encoder=enc)
        for _ in range(3):
            r.score("i drive a car", "the weather is nice")

        assert enc.calls.count("i drive a car") == 1
        assert enc.calls.count("the weather is nice") == 1


class TestPackageExport:
    def test_importable_from_retrieval_package(self):
        from forgettable.retrieval import SemanticRetriever  # noqa: F401
