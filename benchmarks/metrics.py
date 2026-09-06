"""Tier A scoring — grades the keep/drop decision, with retrieval out of the loop.

A retention policy is judged on one question: at day D, is the right set of facts
still live? Retrieval quality never enters, so a zero-dependency library and a
graph-plus-embeddings library are compared on the same axis.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Set


@dataclass(frozen=True)
class CheckpointScore:
    """Score for one policy at one point in simulated time."""

    day: float
    keep_precision: float   # of what survived, how much should have
    keep_recall: float      # of what should have survived, how much did
    keep_f1: float          # harmonic mean — the headline number
    staleness_rate: float   # superseded facts still live / all superseded facts
    live_count: int
    live_bytes: int

    def to_dict(self) -> dict:
        return asdict(self)


def score_checkpoint(
    day: float,
    live_ids: Set[str],
    expected_live_ids: Set[str],
    superseded_ids: Set[str],
    live_bytes: int,
) -> CheckpointScore:
    """
    Grade one snapshot of a policy's live set against ground truth.

    Precision on an empty live set is 1.0 by convention — nothing was wrongly kept.
    That is vacuous, so always read it next to recall, or use keep_f1, which is 0
    for a policy that forgets everything.
    """
    kept_correctly = len(live_ids & expected_live_ids)

    precision = kept_correctly / len(live_ids) if live_ids else 1.0
    recall = kept_correctly / len(expected_live_ids) if expected_live_ids else 1.0

    denom = precision + recall
    f1 = (2 * precision * recall / denom) if denom else 0.0

    staleness = (
        len(live_ids & superseded_ids) / len(superseded_ids) if superseded_ids else 0.0
    )

    return CheckpointScore(
        day=day,
        keep_precision=precision,
        keep_recall=recall,
        keep_f1=f1,
        staleness_rate=staleness,
        live_count=len(live_ids),
        live_bytes=live_bytes,
    )
