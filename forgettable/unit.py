"""MemoryUnit — the atomic unit of forgettable memory."""

from __future__ import annotations

import math
import time
import uuid
from dataclasses import dataclass, field
from enum import IntEnum
from typing import List, Optional


class TrustLevel(IntEnum):
    """Source credibility of a memory. Higher trust = stronger influence on retrieval ranking."""

    USER = 1    # user-provided; may be adversarial or incorrect
    AGENT = 2   # agent-observed; generally reliable
    SYSTEM = 3  # developer-set; treated as ground truth, never overridden


@dataclass
class MemoryUnit:
    """
    A single memory with Ebbinghaus decay and multi-factor importance scoring.

    Retention curve: R(t) = exp(-(t/S)^β)
    Importance:      I(t) = α·relevance + β·freq/(1+freq) + γ·recency
    """

    content: str
    trust: TrustLevel = TrustLevel.AGENT
    relevance: float = 1.0
    access_count: int = 0
    created_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
    pinned: bool = False
    tags: List[str] = field(default_factory=list)
    namespace: str = "default"
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])

    # ------------------------------------------------------------------
    # Core scoring
    # ------------------------------------------------------------------

    def importance(
        self,
        alpha: float = 0.4,
        beta: float = 0.3,
        gamma: float = 0.3,
        now: Optional[float] = None,
    ) -> float:
        """Composite importance: relevance × frequency × recency, trust-weighted."""
        _now = now or time.time()
        freq = self.access_count / (1.0 + self.access_count)
        # Clamp at 0: a last_accessed ahead of `now` (clock skew, replayed logs)
        # otherwise drives the denominator to zero at exactly -1.0 days.
        days_idle = max(0.0, (_now - self.last_accessed) / 86_400)
        recency = 1.0 / (1.0 + days_idle)
        base = alpha * self.relevance + beta * freq + gamma * recency
        # SYSTEM memories get a 20% importance boost; USER memories a 20% penalty
        trust_multiplier = 0.8 + 0.2 * (self.trust.value / TrustLevel.SYSTEM.value)
        return min(base * trust_multiplier, 1.0)

    def retention(
        self,
        beta_decay: float,
        stability_scale: float = 14.0,
        now: Optional[float] = None,
    ) -> float:
        """
        Ebbinghaus retention fraction in [0, 1].

        Formula: R(t) = exp(-(t / (S × scale))^β)

        stability_scale converts the [0,1] importance score into days.
        At max importance (S=1) and β=0.8, half-life ≈ scale × 0.7 days.
        Tune per profile: RESEARCHER=35, ASSISTANT=14, TASK=5.

        Pinned memories always return 1.0.
        beta_decay < 1 → sub-linear (slow fade, LML)
        beta_decay > 1 → super-linear (fast fade, SML)
        """
        if self.pinned:
            return 1.0
        _now = now or time.time()
        t = max(0.0, (_now - self.last_accessed) / 86_400)   # days since last access (never negative)
        S = max(self.importance(now=_now), 1e-9)             # strength in [0, 1]
        return math.exp(-(t / (S * stability_scale)) ** beta_decay)

    # ------------------------------------------------------------------
    # Mutation helpers
    # ------------------------------------------------------------------

    def access(self, relevance: Optional[float] = None, now: Optional[float] = None) -> None:
        """Record an access, updating count, timestamp, and optionally relevance."""
        self.access_count += 1
        self.last_accessed = now or time.time()
        if relevance is not None:
            self.relevance = max(0.0, min(1.0, relevance))

    def age_days(self, now: Optional[float] = None) -> float:
        return ((now or time.time()) - self.created_at) / 86_400

    # ------------------------------------------------------------------
    # Serialization (for backends)
    # ------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "content": self.content,
            "trust": self.trust.value,
            "relevance": self.relevance,
            "access_count": self.access_count,
            "created_at": self.created_at,
            "last_accessed": self.last_accessed,
            "pinned": self.pinned,
            "tags": self.tags,
            "namespace": self.namespace,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "MemoryUnit":
        return cls(
            id=d["id"],
            content=d["content"],
            trust=TrustLevel(d["trust"]),
            relevance=d["relevance"],
            access_count=d["access_count"],
            created_at=d["created_at"],
            last_accessed=d["last_accessed"],
            pinned=d["pinned"],
            tags=d["tags"],
            namespace=d["namespace"],
        )

    def __repr__(self) -> str:
        return f"MemoryUnit(id={self.id!r}, trust={self.trust.name}, content={self.content[:40]!r})"
