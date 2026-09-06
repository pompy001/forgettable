"""Tests for the Tier A runner, driven by two deliberately degenerate policies.

If the harness cannot tell a hoarder from an amnesiac, it cannot tell anything.
"""

from benchmarks.adapters import PolicyAdapter
from benchmarks.corpus import Corpus, Fact
from benchmarks.runner import run_tier_a


class Hoarder(PolicyAdapter):
    """Never forgets anything."""

    name = "hoarder"
    version = "0"

    def __init__(self):
        self._ids = set()

    def observe(self, fact_id, content, at_day, kind=""):
        self._ids.add(fact_id)

    def access(self, fact_id, at_day):
        pass

    def advance_to(self, day):
        pass

    def live_ids(self):
        return set(self._ids)

    def live_bytes(self):
        return len(self._ids) * 10


class Amnesiac(PolicyAdapter):
    """Forgets everything immediately."""

    name = "amnesiac"
    version = "0"

    def observe(self, fact_id, content, at_day, kind=""):
        pass

    def access(self, fact_id, at_day):
        pass

    def advance_to(self, day):
        pass

    def live_ids(self):
        return set()

    def live_bytes(self):
        return 0


CORPUS = Corpus(facts=[
    Fact("keep", "a standing fact", "durable", 0),
    Fact("drop", "a passing remark", "transient", 0, ttl_days=2),
])


class TestRunnerDiscriminates:
    def test_hoarder_has_full_recall_but_leaks_precision(self):
        result = run_tier_a(Hoarder(), CORPUS, checkpoints=(1, 30))
        final = result.checkpoints[-1]
        assert final.keep_recall == 1.0
        assert final.keep_precision < 1.0

    def test_amnesiac_scores_zero_f1(self):
        result = run_tier_a(Amnesiac(), CORPUS, checkpoints=(1, 30))
        assert all(c.keep_f1 == 0.0 for c in result.checkpoints)

    def test_hoarder_beats_amnesiac_on_mean_f1(self):
        hoarder = run_tier_a(Hoarder(), CORPUS, checkpoints=(1, 30))
        amnesiac = run_tier_a(Amnesiac(), CORPUS, checkpoints=(1, 30))
        assert hoarder.mean_f1 > amnesiac.mean_f1


class TestRunnerMechanics:
    def test_one_score_per_checkpoint(self):
        result = run_tier_a(Hoarder(), CORPUS, checkpoints=(1, 7, 30))
        assert [c.day for c in result.checkpoints] == [1, 7, 30]

    def test_result_records_policy_identity(self):
        result = run_tier_a(Hoarder(), CORPUS, checkpoints=(1,))
        assert result.policy == "hoarder"
        assert result.version == "0"

    def test_facts_are_only_observed_once_their_day_arrives(self):
        """A fact observed on day 10 must not reach the policy at the day-1 checkpoint."""
        corpus = Corpus(facts=[Fact("late", "arrives later", "durable", 10)])
        result = run_tier_a(Hoarder(), corpus, checkpoints=(1, 30))
        assert result.checkpoints[0].live_count == 0
        assert result.checkpoints[1].live_count == 1

    def test_serialises_to_json_safe_dict(self):
        import json
        result = run_tier_a(Hoarder(), CORPUS, checkpoints=(1,))
        json.dumps(result.to_dict())


class TestPinningVariant:
    """forgettable's documented answer for standing facts is pin(). Measure both ways."""

    def test_pinned_durables_survive_where_unpinned_ones_do_not(self):
        from benchmarks.adapters import ForgettableAdapter

        corpus = Corpus(facts=[Fact("tz", "Timezone is UTC+5:30", "durable", 0)])

        unpinned = run_tier_a(ForgettableAdapter(profile="task"), corpus, checkpoints=(90,))
        pinned = run_tier_a(
            ForgettableAdapter(profile="task", pin_kinds=("durable",)), corpus, checkpoints=(90,)
        )

        assert unpinned.checkpoints[0].keep_recall == 0.0
        assert pinned.checkpoints[0].keep_recall == 1.0

    def test_pin_kinds_is_recorded_in_the_policy_name(self):
        from benchmarks.adapters import ForgettableAdapter

        adapter = ForgettableAdapter(profile="assistant", pin_kinds=("durable",))
        assert "pinned" in adapter.name


class TestEventOrdering:
    """Events must reach the policy on the day they happen — never early, never batched.

    Batching accesses at the checkpoint let a day-28 access land while simulated time
    was still day 27, putting last_accessed in the future and crashing forgettable's
    importance() with a division by zero that its silent-failure wrapper hid.
    """

    def test_access_is_never_delivered_ahead_of_the_simulated_clock(self):
        """The runner must interleave events with daily stepping, not batch them.

        Batching every access up to a checkpoint and only then stepping through the
        interval leaves the clock behind an already-applied access, which is what put
        last_accessed in the future and crashed forgettable's importance().
        """

        class ClockTracking(Hoarder):
            def __init__(self):
                super().__init__()
                self.current_day = 0
                self.deliveries = []

            def advance_to(self, day):
                self.current_day = day

            def access(self, fact_id, at_day):
                self.deliveries.append((self.current_day, at_day))

        adapter = ClockTracking()
        corpus = Corpus(facts=[
            Fact("f", "used much later", "reinforced", 0, access_days=(28,)),
        ])
        run_tier_a(adapter, corpus, checkpoints=(14, 30))

        assert adapter.deliveries, "access was never delivered"
        for clock, at_day in adapter.deliveries:
            assert at_day <= clock + 1, (
                f"access for day {at_day} delivered while the clock was at day {clock}"
            )

    def test_no_runtime_warnings_from_forgettable(self):
        import warnings
        from benchmarks.adapters import ForgettableAdapter
        from benchmarks.corpus import DEFAULT_CORPUS

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            run_tier_a(ForgettableAdapter(profile="assistant"), DEFAULT_CORPUS)
        assert [str(w.message) for w in caught] == []


class TestPolicyNaming:
    def test_every_configured_policy_has_a_unique_name(self):
        from benchmarks.run_tier_a import build_policies

        names = [p.name for p in build_policies()]
        assert len(names) == len(set(names)), names

    def test_name_identifies_the_profile(self):
        from benchmarks.adapters import ForgettableAdapter

        assert "researcher" in ForgettableAdapter(profile="researcher").name
