"""Tests for library adapters — driven against each library's real source."""

import pytest

from benchmarks.corpus import Corpus, Fact
from benchmarks.runner import run_tier_a

try:
    from benchmarks.adapters import MemoryDecayEngineAdapter
    _AVAILABLE = MemoryDecayEngineAdapter.source_available()
except Exception:
    _AVAILABLE = False

requires_mde = pytest.mark.skipif(
    not _AVAILABLE,
    reason="memory-decay-engine source not vendored — run benchmarks/fetch_vendor.sh",
)


class TestSteppingCadence:
    """Eviction is only evaluated when step() is called, so cadence must be uniform."""

    def test_forgettable_steps_once_per_day_not_once_per_checkpoint(self):
        from benchmarks.adapters import ForgettableAdapter

        adapter = ForgettableAdapter(profile="assistant")
        adapter.advance_to(10)
        assert adapter.steps_taken == 10

    def test_advancing_never_steps_backwards(self):
        from benchmarks.adapters import ForgettableAdapter

        adapter = ForgettableAdapter(profile="assistant")
        adapter.advance_to(5)
        adapter.advance_to(5)
        assert adapter.steps_taken == 5


@requires_mde
class TestMemoryDecayEngineAdapter:
    def test_reports_identity_and_pinned_revision(self):
        a = MemoryDecayEngineAdapter()
        assert a.name.startswith("memory-decay-engine")
        assert a.version  # pinned revision or "vendored"

    def test_does_not_use_the_oracle_label(self):
        assert MemoryDecayEngineAdapter().uses_oracle is False

    def test_repeatedly_recalled_fact_survives(self):
        """Its stated advantage: recall reinforces stability non-linearly."""
        corpus = Corpus(facts=[
            Fact("used", "a fact the agent keeps needing", "reinforced", 0,
                 access_days=tuple(range(1, 30))),
        ])
        result = run_tier_a(MemoryDecayEngineAdapter(), corpus, checkpoints=(30,))
        assert result.checkpoints[0].keep_recall == 1.0

    def test_untouched_transient_fact_is_evicted(self):
        corpus = Corpus(facts=[
            Fact("noise", "a passing remark", "transient", 0, ttl_days=2),
        ])
        result = run_tier_a(MemoryDecayEngineAdapter(), corpus, checkpoints=(30,))
        assert result.checkpoints[0].live_count == 0

    def test_day_to_turn_mapping_is_declared(self):
        """The library is turn-based; the mapping to days is a modelling choice."""
        a = MemoryDecayEngineAdapter(turns_per_day=2.0)
        assert a.turns_per_day == 2.0
        assert "2.0turns/day" in a.name

    def test_recency_baseline_variant_is_available(self):
        a = MemoryDecayEngineAdapter(engine="recency")
        assert "recency" in a.name
