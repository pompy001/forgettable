"""Tests for the Tier A corpus — the ground truth every policy is graded against."""

from benchmarks.corpus import DEFAULT_CORPUS, Corpus, Fact


def _corpus(*facts: Fact) -> Corpus:
    return Corpus(facts=list(facts))


class TestDurableFacts:
    def test_durable_fact_is_expected_live_forever_after_observation(self):
        c = _corpus(Fact("tz", "Timezone is UTC+5:30", kind="durable", observed_day=0))
        assert "tz" in c.expected_live_at(0)
        assert "tz" in c.expected_live_at(90)

    def test_fact_is_not_expected_live_before_it_is_observed(self):
        c = _corpus(Fact("tz", "Timezone is UTC+5:30", kind="durable", observed_day=10))
        assert "tz" not in c.expected_live_at(9)
        assert "tz" in c.expected_live_at(10)


class TestTransientFacts:
    def test_transient_fact_expires_after_its_ttl(self):
        c = _corpus(Fact("bug", "Debugging a 500 right now", kind="transient",
                         observed_day=0, ttl_days=3))
        assert "bug" in c.expected_live_at(2)
        assert "bug" not in c.expected_live_at(3)
        assert "bug" not in c.expected_live_at(30)


class TestReinforcedFacts:
    def test_reinforced_fact_stays_expected_live(self):
        c = _corpus(Fact("stack", "Project uses FastAPI", kind="reinforced",
                         observed_day=0, access_days=(2, 5, 9, 20)))
        assert "stack" in c.expected_live_at(30)


class TestSupersededFacts:
    def test_old_version_expected_live_only_until_replacement_arrives(self):
        c = _corpus(
            Fact("v1", "Prefers JSON output", kind="superseded", observed_day=0,
                 superseded_on_day=12),
            Fact("v2", "Prefers YAML output", kind="durable", observed_day=12),
        )
        assert "v1" in c.expected_live_at(11)
        assert "v1" not in c.expected_live_at(12)
        assert "v2" in c.expected_live_at(12)

    def test_old_version_counts_as_superseded_only_after_replacement(self):
        c = _corpus(Fact("v1", "Prefers JSON output", kind="superseded",
                         observed_day=0, superseded_on_day=12))
        assert c.superseded_at(11) == set()
        assert c.superseded_at(12) == {"v1"}


class TestDefaultCorpus:
    def test_contains_all_four_fact_kinds(self):
        kinds = {f.kind for f in DEFAULT_CORPUS.facts}
        assert kinds == {"durable", "transient", "reinforced", "superseded"}

    def test_every_superseded_fact_has_a_replacement_day(self):
        for f in DEFAULT_CORPUS.facts:
            if f.kind == "superseded":
                assert f.superseded_on_day is not None, f.id

    def test_all_transient_facts_are_gone_by_the_last_checkpoint(self):
        live = DEFAULT_CORPUS.expected_live_at(90)
        transient = {f.id for f in DEFAULT_CORPUS.facts if f.kind == "transient"}
        assert live & transient == set()

    def test_durable_and_reinforced_facts_all_survive(self):
        live = DEFAULT_CORPUS.expected_live_at(90)
        keepers = {f.id for f in DEFAULT_CORPUS.facts if f.kind in ("durable", "reinforced")}
        assert keepers <= live

    def test_ground_truth_is_stable_once_every_fact_is_observed(self):
        """Nothing is observed after day 26, so day 30 and day 90 must agree."""
        assert DEFAULT_CORPUS.expected_live_at(30) == DEFAULT_CORPUS.expected_live_at(90)

    def test_a_real_fraction_of_the_corpus_should_be_dropped(self):
        """If almost nothing needs forgetting, the benchmark proves nothing."""
        live = DEFAULT_CORPUS.expected_live_at(90)
        assert 0 < len(live) < len(DEFAULT_CORPUS.facts) * 0.75

    def test_ids_are_unique(self):
        ids = [f.id for f in DEFAULT_CORPUS.facts]
        assert len(ids) == len(set(ids))
