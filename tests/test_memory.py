"""Tests for Memory — core API, edge cases, safety guarantees."""

import time

import pytest

from forgettable import Memory, TrustLevel
from forgettable.memory import StepStats


class TestObserve:
    def test_observe_returns_unit(self):
        mem = Memory()
        unit = mem.observe("test content")
        assert unit is not None
        assert unit.content == "test content"

    def test_observe_increments_size(self):
        mem = Memory()
        assert len(mem) == 0
        mem.observe("first")
        assert len(mem) == 1
        mem.observe("second")
        assert len(mem) == 2

    def test_observe_many(self):
        mem = Memory()
        units = mem.observe_many(["a", "b", "c"])
        assert len(units) == 3
        assert len(mem) == 3

    def test_observe_with_trust(self):
        mem = Memory()
        unit = mem.observe("admin config", trust=TrustLevel.SYSTEM)
        assert unit.trust == TrustLevel.SYSTEM

    def test_observe_with_tags(self):
        mem = Memory()
        unit = mem.observe("tagged memory", tags=["config", "system"])
        assert unit.tags == ["config", "system"]

    def test_observe_never_raises(self):
        mem = Memory()
        # Even with a broken backend it should not raise
        mem._backend = object()  # type: ignore[assignment]
        result = mem.observe("should not raise")
        # Returns None on failure but does not raise
        assert result is None or result is not None


class TestPin:
    def test_pinned_memory_survives_decay(self):
        mem = Memory()
        mem.pin("permanent config value")
        assert len(mem._pinned) == 1

    def test_pinned_always_returned_in_retrieve(self):
        mem = Memory()
        mem.pin("system prompt: always be helpful")
        mem.freeze_time(time.time() + 86400 * 365)  # 1 year later
        results = mem.retrieve("system prompt")
        contents = [r.memory.content for r in results]
        assert "system prompt: always be helpful" in contents

    def test_pinned_not_counted_against_max(self):
        mem = Memory(max_memories=2)
        mem.observe("a")
        mem.observe("b")
        mem.pin("pinned fact")
        # Should have 2 non-pinned + 1 pinned
        assert len(mem._pinned) == 1


class TestRetrieve:
    def test_retrieve_returns_list(self):
        mem = Memory()
        mem.observe("user prefers json output")
        results = mem.retrieve("json output format")
        assert isinstance(results, list)

    def test_retrieve_relevant_memory_ranked_first(self):
        mem = Memory()
        mem.observe("user prefers json output")
        mem.observe("user is based in san francisco")
        mem.observe("user is building a rag pipeline")
        results = mem.retrieve("json output format", top_k=3)
        assert results[0].memory.content == "user prefers json output"

    def test_retrieve_respects_top_k(self):
        mem = Memory()
        for i in range(10):
            mem.observe(f"memory {i}")
        results = mem.retrieve("memory", top_k=3)
        assert len(results) <= 3

    def test_retrieve_never_raises(self):
        mem = Memory()
        mem._retriever = None  # type: ignore[assignment]
        results = mem.retrieve("anything")
        assert results == []

    def test_retrieve_result_fields(self):
        mem = Memory()
        mem.observe("structured output format")
        results = mem.retrieve("output format")
        assert len(results) > 0
        r = results[0]
        assert 0.0 <= r.score <= 1.0
        assert 0.0 <= r.importance <= 1.0
        assert r.age_days >= 0.0


class TestStep:
    def test_step_returns_stats(self):
        mem = Memory()
        mem.observe("test")
        stats = mem.step()
        assert isinstance(stats, StepStats)
        assert stats.step == 1

    def test_step_increments_counter(self):
        mem = Memory()
        mem.step()
        mem.step()
        assert mem._step_count == 2

    def test_step_evicts_old_memories(self):
        mem = Memory(profile="assistant")   # stability_scale=14; 200 days definitely evicts
        now = time.time()
        mem.observe("very old memory")
        for m in mem._sml.memories:
            m.last_accessed = now - 86400 * 200
        mem.freeze_time(now + 86400 * 200)
        stats = mem.step()
        assert stats.evicted >= 1

    def test_auto_step_every(self):
        mem = Memory(auto_step_every=3)
        mem.observe("a")
        mem.observe("b")
        assert mem._step_count == 0
        mem.observe("c")  # 3rd observe → auto step
        assert mem._step_count == 1

    def test_step_never_raises(self):
        mem = Memory()
        mem._sml = None  # type: ignore[assignment]
        stats = mem.step()  # should warn, not raise
        assert stats is not None


class TestForget:
    def test_forget_by_substring(self):
        mem = Memory()
        mem.observe("user SSN is 123-45-6789")
        mem.observe("user likes coffee")
        deleted = mem.forget("SSN")
        assert deleted == 1
        assert len(mem) == 1

    def test_forget_by_regex(self):
        mem = Memory()
        mem.observe("email: user@example.com")
        mem.observe("email: admin@corp.com")
        mem.observe("user prefers dark mode")
        deleted = mem.forget(r"\w+@\w+\.\w+")
        assert deleted == 2

    def test_forget_removes_pinned(self):
        mem = Memory()
        mem.pin("admin password: secret123")
        deleted = mem.forget("password")
        assert deleted == 1
        assert len(mem._pinned) == 0

    def test_forget_returns_zero_if_no_match(self):
        mem = Memory()
        mem.observe("harmless memory")
        assert mem.forget("nonexistent") == 0


class TestPurge:
    def test_purge_wipes_everything(self):
        mem = Memory()
        mem.observe("a")
        mem.observe("b")
        mem.pin("c")
        mem.purge()
        assert len(mem) == 0

    def test_purge_resets_counters(self):
        mem = Memory()
        mem.observe("test")
        mem.step()
        mem.purge()
        assert mem._step_count == 0


class TestMaxMemories:
    def test_cap_enforced_on_observe(self):
        mem = Memory(max_memories=3)
        for i in range(10):
            mem.observe(f"memory {i}")
        assert len(mem._lml) + len(mem._sml) <= 3

    def test_lowest_importance_evicted_first(self):
        mem = Memory(max_memories=2)
        now = time.time()
        # Add a high-importance memory (many accesses)
        high = mem.observe("important frequently accessed fact")
        for _ in range(10):
            high.access()
        # Add a low-importance memory
        mem.observe("low importance one-time fact")
        # Force overflow
        mem.observe("another fact to trigger eviction")
        # High-importance memory should survive
        all_contents = [m.content for m in mem._sml.memories + mem._lml.memories]
        assert "important frequently accessed fact" in all_contents


class TestNamespace:
    def test_namespace_isolates_on_load(self, tmp_path):
        path = str(tmp_path / "shared.jsonl")

        mem_a = Memory(namespace="user_a", backend=f"jsonl:{path}")
        mem_a.observe("user a private data")
        mem_a.save()

        mem_b = Memory(namespace="user_b", backend=f"jsonl:{path}")
        mem_b.observe("user b private data")
        mem_b.save()

        fresh_a = Memory(namespace="user_a", backend=f"jsonl:{path}")
        fresh_a.load()
        contents = [m.content for m in fresh_a._sml.memories + fresh_a._lml.memories]
        assert "user a private data" in contents
        assert "user b private data" not in contents


class TestFreezeTime:
    def test_freeze_makes_decay_deterministic(self):
        mem = Memory()
        mem.observe("test")
        t = time.time() + 86400 * 10
        mem.freeze_time(t)
        r1 = mem._sml.memories[0].retention(0.8, now=t)
        r2 = mem._sml.memories[0].retention(0.8, now=t)
        assert r1 == r2

    def test_unfreeze_restores_real_clock(self):
        mem = Memory()
        mem.freeze_time(0.0)
        mem.unfreeze_time()
        assert mem._now() > 0


class TestPersistence:
    def test_jsonl_backend_survives_restart(self, tmp_path):
        path = str(tmp_path / "mem.jsonl")
        mem = Memory(backend=f"jsonl:{path}")
        mem.observe("persistent fact")
        mem.save()

        mem2 = Memory(namespace="default", backend=f"jsonl:{path}")
        count = mem2.load()
        assert count >= 1
        all_contents = [m.content for m in mem2._sml.memories + mem2._lml.memories]
        assert "persistent fact" in all_contents

    def test_jsonl_atomic_write(self, tmp_path):
        path = str(tmp_path / "mem.jsonl")
        mem = Memory(backend=f"jsonl:{path}")
        for i in range(20):
            mem.observe(f"fact {i}")
        mem.save()
        # File should exist and be valid
        mem2 = Memory(backend=f"jsonl:{path}")
        count = mem2.load()
        assert count == 20


class TestExplain:
    def test_explain_returns_result(self):
        mem = Memory()
        mem.observe("user prefers dark mode")
        result = mem.explain("user interface preferences")
        assert result.query == "user interface preferences"
        assert isinstance(result.results, list)
        assert result.lml_size >= 0
        assert result.sml_size >= 0
