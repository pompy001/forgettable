"""Tier A corpus — a fixed, inspectable event log with declared ground truth.

The corpus is hand-written rather than randomly generated on purpose. Anyone
reviewing the benchmark can read every fact and check for themselves that the
ground truth is fair, and there is no seed to accuse us of having tuned.

Four kinds of fact, each testing a different property of a retention policy:

    durable     a standing fact. Must survive indefinitely.
    transient   true only for a while. Must be gone after its ttl.
    reinforced  a durable fact the agent keeps using. A policy that decays on age
                alone drops it; one that credits frequency keeps it.
    superseded  contradicted later. Must be gone once its replacement lands, and
                counts toward the staleness rate for as long as it lingers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Set


@dataclass(frozen=True)
class Fact:
    id: str
    content: str
    kind: str                                  # durable | transient | reinforced | superseded
    observed_day: float
    ttl_days: Optional[float] = None           # transient only
    access_days: Sequence[float] = ()          # reinforced only
    superseded_on_day: Optional[float] = None  # superseded only


@dataclass
class Corpus:
    facts: List[Fact] = field(default_factory=list)

    def expected_live_at(self, day: float) -> Set[str]:
        """The set of fact ids a correct retention policy would still be holding."""
        live: Set[str] = set()
        for f in self.facts:
            if day < f.observed_day:
                continue
            if f.kind == "transient":
                if f.ttl_days is not None and day >= f.observed_day + f.ttl_days:
                    continue
            elif f.kind == "superseded":
                if f.superseded_on_day is not None and day >= f.superseded_on_day:
                    continue
            live.add(f.id)
        return live

    def superseded_at(self, day: float) -> Set[str]:
        """Facts whose replacement has already arrived — holding these is staleness."""
        return {
            f.id
            for f in self.facts
            if f.kind == "superseded"
            and f.superseded_on_day is not None
            and day >= f.superseded_on_day
        }

    def events(self) -> List[Fact]:
        """Facts in observation order, for replay through a policy."""
        return sorted(self.facts, key=lambda f: f.observed_day)


# ---------------------------------------------------------------------------
# The default corpus: one plausible month with an engineering assistant.
# ---------------------------------------------------------------------------

DEFAULT_CORPUS = Corpus(facts=[
    # -- durable: standing facts that must never be dropped ------------------
    Fact("tz",       "User's timezone is UTC+5:30",                      "durable", 0),
    Fact("lang",     "User writes Python, not JavaScript",               "durable", 0),
    Fact("role",     "User works on payments infrastructure",            "durable", 1),
    Fact("db",       "Production database is PostgreSQL 16",             "durable", 3),
    Fact("team",     "User's team owns the settlement service",          "durable", 8),

    # -- reinforced: durable facts the agent keeps reaching for --------------
    Fact("stack",    "Service is built with FastAPI",                    "reinforced", 0,
         access_days=(2, 5, 9, 14, 21, 28)),
    Fact("style",    "User wants terse answers, no preamble",            "reinforced", 1,
         access_days=(3, 7, 12, 19, 26)),
    Fact("deploy",   "Deploys go out on Tuesdays",                       "reinforced", 4,
         access_days=(11, 18, 25)),

    # -- transient: true for a while, then noise -----------------------------
    Fact("bug500",   "Currently debugging a 500 on /checkout",           "transient", 0, ttl_days=3),
    Fact("mtg",      "Standup moved to 10am this week",                  "transient", 1, ttl_days=7),
    Fact("branch",   "Working on branch fix/settlement-retry",           "transient", 2, ttl_days=5),
    Fact("flaky",    "CI is flaky today, rerun failed jobs",             "transient", 5, ttl_days=2),
    Fact("oncall",   "User is on call this week",                        "transient", 7, ttl_days=7),
    Fact("perf",     "Investigating p99 latency spike right now",        "transient", 12, ttl_days=4),
    Fact("review",   "Waiting on review for PR #482",                    "transient", 15, ttl_days=6),
    Fact("incident", "Incident bridge open for payment failures",        "transient", 22, ttl_days=1),

    # -- superseded: contradicted later; lingering here is staleness ---------
    Fact("fmt_v1",   "User prefers JSON output format",                  "superseded", 0,
         superseded_on_day=12),
    Fact("fmt_v2",   "User prefers YAML output format",                  "durable", 12),
    Fact("env_v1",   "Staging runs on Kubernetes 1.28",                  "superseded", 2,
         superseded_on_day=17),
    Fact("env_v2",   "Staging runs on Kubernetes 1.31",                  "durable", 17),
    Fact("owner_v1", "Settlement service owned by the platform team",    "superseded", 6,
         superseded_on_day=20),
    Fact("owner_v2", "Settlement service owned by the payments team",    "durable", 20),
    Fact("sla_v1",   "Settlement SLA is 4 hours",                        "superseded", 9,
         superseded_on_day=26),
    Fact("sla_v2",   "Settlement SLA is 90 minutes",                     "durable", 26),
])

CHECKPOINT_DAYS = (1, 7, 14, 30, 90)
