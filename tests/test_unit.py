"""Tests for MemoryUnit — decay, importance, trust, serialization."""

import math
import time

import pytest

from forgettable.unit import MemoryUnit, TrustLevel


class TestImportance:
    def test_fresh_memory_has_high_importance(self):
        m = MemoryUnit("test", relevance=1.0)
        assert m.importance() > 0.5

    def test_accessed_memory_has_higher_importance(self):
        m1 = MemoryUnit("test", relevance=0.5)
        m2 = MemoryUnit("test", relevance=0.5)
        m2.access()
        m2.access()
        assert m2.importance() > m1.importance()

    def test_system_trust_boosts_importance(self):
        user = MemoryUnit("fact", trust=TrustLevel.USER)
        system = MemoryUnit("fact", trust=TrustLevel.SYSTEM)
        assert system.importance() > user.importance()

    def test_importance_capped_at_one(self):
        m = MemoryUnit("test", relevance=1.0, trust=TrustLevel.SYSTEM)
        for _ in range(100):
            m.access()
        assert m.importance() <= 1.0

    def test_importance_with_frozen_time(self):
        now = time.time()
        m = MemoryUnit("test", created_at=now - 86400 * 5, last_accessed=now - 86400 * 5)
        future = now + 86400 * 30
        stale_importance = m.importance(now=future)
        fresh_importance = m.importance(now=now)
        assert fresh_importance > stale_importance


class TestRetention:
    def test_pinned_always_returns_one(self):
        m = MemoryUnit("pinned", pinned=True, last_accessed=0.0)
        assert m.retention(beta_decay=1.2) == 1.0

    def test_new_memory_high_retention(self):
        m = MemoryUnit("new", last_accessed=time.time())
        assert m.retention(beta_decay=0.8, stability_scale=14) > 0.95

    def test_old_memory_low_retention(self):
        m = MemoryUnit("old", last_accessed=time.time() - 86400 * 60)
        assert m.retention(beta_decay=1.2, stability_scale=14) < 0.5

    def test_sub_linear_decays_slower_than_super_linear(self):
        t_old = time.time() - 86400 * 7
        m1 = MemoryUnit("fact", last_accessed=t_old)
        m2 = MemoryUnit("fact", last_accessed=t_old)
        assert m1.retention(beta_decay=0.8, stability_scale=14) > m2.retention(beta_decay=1.2, stability_scale=14)

    def test_frozen_time_deterministic(self):
        m = MemoryUnit("test")
        now = time.time()
        r1 = m.retention(beta_decay=0.8, stability_scale=14, now=now)
        r2 = m.retention(beta_decay=0.8, stability_scale=14, now=now)
        assert r1 == r2


class TestAccess:
    def test_access_increments_count(self):
        m = MemoryUnit("test")
        assert m.access_count == 0
        m.access()
        assert m.access_count == 1

    def test_access_updates_relevance(self):
        m = MemoryUnit("test", relevance=0.5)
        m.access(relevance=0.9)
        assert m.relevance == 0.9

    def test_access_clamps_relevance(self):
        m = MemoryUnit("test")
        m.access(relevance=1.5)
        assert m.relevance <= 1.0
        m.access(relevance=-0.5)
        assert m.relevance >= 0.0


class TestSerialization:
    def test_round_trip(self):
        m = MemoryUnit(
            content="test fact",
            trust=TrustLevel.SYSTEM,
            relevance=0.8,
            tags=["config", "system"],
            namespace="user_42",
        )
        m.access()
        restored = MemoryUnit.from_dict(m.to_dict())

        assert restored.content == m.content
        assert restored.trust == m.trust
        assert restored.relevance == m.relevance
        assert restored.tags == m.tags
        assert restored.namespace == m.namespace
        assert restored.access_count == m.access_count
        assert restored.id == m.id

    def test_trust_level_preserved(self):
        for trust in TrustLevel:
            m = MemoryUnit("test", trust=trust)
            assert MemoryUnit.from_dict(m.to_dict()).trust == trust


class TestClockSkew:
    """A last_accessed timestamp ahead of now must not break scoring.

    Clock skew is normal in production: NTP corrections, multi-host writers,
    replayed event logs. Before this guard, days_idle == -1.0 made the recency
    denominator zero and ZeroDivisionError propagated out of importance().
    """

    def test_future_timestamp_does_not_raise(self):
        now = time.time()
        m = MemoryUnit("fact", last_accessed=now + 86400)
        m.importance(now=now)   # exactly -1.0 days idle

    def test_future_timestamp_scores_as_freshly_accessed(self):
        now = time.time()
        future = MemoryUnit("fact", last_accessed=now + 86400 * 3)
        fresh = MemoryUnit("fact", last_accessed=now)
        assert future.importance(now=now) == pytest.approx(fresh.importance(now=now))

    def test_retention_survives_a_future_timestamp(self):
        now = time.time()
        m = MemoryUnit("fact", last_accessed=now + 86400)
        assert 0.0 <= m.retention(beta_decay=0.8, now=now) <= 1.0
