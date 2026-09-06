"""Tests for Tier A scoring — the keep/drop decision, isolated from retrieval."""

import pytest

from benchmarks.metrics import score_checkpoint


class TestPerfectPolicy:
    def test_exact_match_scores_one(self):
        s = score_checkpoint(
            day=7, live_ids={"a", "b"}, expected_live_ids={"a", "b"},
            superseded_ids=set(), live_bytes=100,
        )
        assert s.keep_precision == 1.0
        assert s.keep_recall == 1.0
        assert s.keep_f1 == 1.0


class TestHoarder:
    """A policy that never forgets: perfect recall, poor precision."""

    def test_keeping_everything_has_full_recall_but_low_precision(self):
        s = score_checkpoint(
            day=7, live_ids={"a", "b", "c", "d"}, expected_live_ids={"a", "b"},
            superseded_ids=set(), live_bytes=200,
        )
        assert s.keep_recall == 1.0
        assert s.keep_precision == pytest.approx(0.5)


class TestAmnesiac:
    """A policy that drops everything must not look good."""

    def test_dropping_everything_scores_zero_f1(self):
        s = score_checkpoint(
            day=7, live_ids=set(), expected_live_ids={"a", "b"},
            superseded_ids=set(), live_bytes=0,
        )
        assert s.keep_recall == 0.0
        assert s.keep_f1 == 0.0

    def test_empty_live_set_has_vacuous_precision(self):
        """Nothing was wrongly kept, so precision is 1.0 by convention. F1 catches it."""
        s = score_checkpoint(
            day=7, live_ids=set(), expected_live_ids={"a"},
            superseded_ids=set(), live_bytes=0,
        )
        assert s.keep_precision == 1.0


class TestStaleness:
    def test_superseded_fact_still_live_counts_as_stale(self):
        s = score_checkpoint(
            day=30, live_ids={"old", "new"}, expected_live_ids={"new"},
            superseded_ids={"old"}, live_bytes=50,
        )
        assert s.staleness_rate == 1.0

    def test_evicted_superseded_fact_is_not_stale(self):
        s = score_checkpoint(
            day=30, live_ids={"new"}, expected_live_ids={"new"},
            superseded_ids={"old"}, live_bytes=25,
        )
        assert s.staleness_rate == 0.0

    def test_no_superseded_facts_means_no_staleness(self):
        s = score_checkpoint(
            day=1, live_ids={"a"}, expected_live_ids={"a"},
            superseded_ids=set(), live_bytes=10,
        )
        assert s.staleness_rate == 0.0


class TestStorageIsRecorded:
    def test_live_count_and_bytes_are_carried_through(self):
        s = score_checkpoint(
            day=14, live_ids={"a", "b", "c"}, expected_live_ids={"a"},
            superseded_ids=set(), live_bytes=333,
        )
        assert s.live_count == 3
        assert s.live_bytes == 333
        assert s.day == 14
