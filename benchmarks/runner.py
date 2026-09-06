"""Tier A runner — replays a corpus through one policy and scores the keep/drop calls."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Sequence

from benchmarks.adapters import PolicyAdapter
from benchmarks.corpus import CHECKPOINT_DAYS, Corpus
from benchmarks.metrics import CheckpointScore, score_checkpoint


@dataclass
class TierAResult:
    policy: str
    version: str
    checkpoints: List[CheckpointScore] = field(default_factory=list)

    @property
    def mean_f1(self) -> float:
        if not self.checkpoints:
            return 0.0
        return sum(c.keep_f1 for c in self.checkpoints) / len(self.checkpoints)

    @property
    def mean_staleness(self) -> float:
        if not self.checkpoints:
            return 0.0
        return sum(c.staleness_rate for c in self.checkpoints) / len(self.checkpoints)

    def to_dict(self) -> dict:
        return {
            "policy": self.policy,
            "version": self.version,
            "mean_f1": self.mean_f1,
            "mean_staleness": self.mean_staleness,
            "checkpoints": [c.to_dict() for c in self.checkpoints],
        }


def run_tier_a(
    adapter: PolicyAdapter,
    corpus: Corpus,
    checkpoints: Sequence[float] = CHECKPOINT_DAYS,
) -> TierAResult:
    """
    Replay `corpus` through `adapter`, scoring the live set at each checkpoint.

    Events are delivered in simulated-time order and interleaved with the
    checkpoints, so a fact observed on day 10 is not visible at the day-1 mark.
    """
    result = TierAResult(policy=adapter.name, version=adapter.version)
    events = corpus.events()
    accesses = sorted((day, f.id) for f in corpus.facts for day in f.access_days)

    next_event = 0
    next_access = 0
    checkpoints_left = sorted(checkpoints)
    last_day = int(max(checkpoints)) if checkpoints else 0

    for day in range(0, last_day + 1):
        # Deliver everything that happens on this day, before time moves on.
        while next_event < len(events) and events[next_event].observed_day <= day:
            f = events[next_event]
            adapter.observe(f.id, f.content, f.observed_day, f.kind)
            next_event += 1

        while next_access < len(accesses) and accesses[next_access][0] <= day:
            access_day, fact_id = accesses[next_access]
            adapter.access(fact_id, access_day)
            next_access += 1

        adapter.advance_to(day)

        while checkpoints_left and checkpoints_left[0] <= day:
            checkpoint = checkpoints_left.pop(0)
            result.checkpoints.append(
                score_checkpoint(
                    day=checkpoint,
                    live_ids=adapter.live_ids(),
                    expected_live_ids=corpus.expected_live_at(checkpoint),
                    superseded_ids=corpus.superseded_at(checkpoint),
                    live_bytes=adapter.live_bytes(),
                )
            )

    return result
