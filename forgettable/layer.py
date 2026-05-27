"""FadeMemLayer — a single memory tier with Ebbinghaus decay."""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

from forgettable.unit import MemoryUnit


class FadeMemLayer:
    """
    A memory tier (LML or SML) backed by an in-memory list.

    Two instances form the dual-layer hierarchy inside Memory:
      LML — long-term,  beta_decay=0.8, slow sub-linear fade
      SML — short-term, beta_decay=1.2, fast super-linear fade

    Parameters
    ----------
    beta_decay        : Ebbinghaus exponent (< 1 LML, > 1 SML)
    eviction_threshold: retention below this → evict permanently
    promote_threshold : importance above this → candidate for LML promotion (SML only)
    demote_threshold  : importance below this → candidate for SML demotion (LML only)
    imp_alpha/beta/gamma: importance scoring weights
    """

    def __init__(
        self,
        beta_decay: float,
        stability_scale: float = 14.0,
        eviction_threshold: float = 0.10,
        promote_threshold: float = 0.70,
        demote_threshold: float = 0.30,
        imp_alpha: float = 0.4,
        imp_beta: float = 0.3,
        imp_gamma: float = 0.3,
    ) -> None:
        self.beta_decay = beta_decay
        self.stability_scale = stability_scale
        self.eviction_threshold = eviction_threshold
        self.promote_threshold = promote_threshold
        self.demote_threshold = demote_threshold
        self.imp_alpha = imp_alpha
        self.imp_beta = imp_beta
        self.imp_gamma = imp_gamma
        self.memories: List[MemoryUnit] = []

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def add(self, memory: MemoryUnit) -> None:
        self.memories.append(memory)

    def add_many(self, memories: List[MemoryUnit]) -> None:
        self.memories.extend(memories)

    def remove_by_id(self, memory_id: str) -> bool:
        before = len(self.memories)
        self.memories = [m for m in self.memories if m.id != memory_id]
        return len(self.memories) < before

    # ------------------------------------------------------------------
    # Decay cycle
    # ------------------------------------------------------------------

    def decay(self, now: Optional[float] = None) -> int:
        """
        Evict memories whose retention falls below eviction_threshold.
        Pinned memories are always kept.
        Returns number of evicted memories.
        """
        before = len(self.memories)
        self.memories = [
            m for m in self.memories
            if m.pinned or m.retention(self.beta_decay, self.stability_scale, now=now) > self.eviction_threshold
        ]
        return before - len(self.memories)

    def pop_promotable(self, now: Optional[float] = None) -> List[MemoryUnit]:
        """Remove and return memories with importance >= promote_threshold (SML → LML)."""
        promotable = [
            m for m in self.memories
            if not m.pinned and self._imp(m, now) >= self.promote_threshold
        ]
        ids = {m.id for m in promotable}
        self.memories = [m for m in self.memories if m.id not in ids]
        return promotable

    def pop_demotable(self, now: Optional[float] = None) -> List[MemoryUnit]:
        """
        Remove and return memories with importance <= demote_threshold (LML → SML).
        Uses hysteresis: only demote if retention is still above eviction floor
        (prevents thrashing between eviction and demotion).
        """
        demotable = [
            m for m in self.memories
            if not m.pinned
            and self._imp(m, now) <= self.demote_threshold
            and m.retention(self.beta_decay, self.stability_scale, now=now) > self.eviction_threshold
        ]
        ids = {m.id for m in demotable}
        self.memories = [m for m in self.memories if m.id not in ids]
        return demotable

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def retrieve(
        self,
        relevance_fn: Callable[[str], float],
        top_k: int = 5,
        now: Optional[float] = None,
    ) -> List[Tuple[MemoryUnit, float]]:
        """
        Score all memories, update access metadata, return top_k sorted by composite score.
        Returns list of (MemoryUnit, retrieval_score) tuples.
        """
        scored = []
        for m in self.memories:
            ret_score = relevance_fn(m.content)
            m.access(relevance=ret_score, now=now)
            scored.append((m, ret_score))
        scored.sort(key=lambda x: self._composite(x[0], x[1], now), reverse=True)
        return scored[:top_k]

    # ------------------------------------------------------------------
    # Enforcement
    # ------------------------------------------------------------------

    def evict_lowest(self, count: int, now: Optional[float] = None) -> List[MemoryUnit]:
        """Forcibly evict the `count` lowest-importance non-pinned memories."""
        non_pinned = sorted(
            [m for m in self.memories if not m.pinned],
            key=lambda m: self._imp(m, now),
        )
        to_evict = non_pinned[:count]
        ids = {m.id for m in to_evict}
        self.memories = [m for m in self.memories if m.id not in ids]
        return to_evict

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _imp(self, m: MemoryUnit, now: Optional[float] = None) -> float:
        return m.importance(
            alpha=self.imp_alpha,
            beta=self.imp_beta,
            gamma=self.imp_gamma,
            now=now,
        )

    def _composite(
        self,
        m: MemoryUnit,
        ret_score: float,
        now: Optional[float] = None,
    ) -> float:
        imp = self._imp(m, now)
        trust_w = m.trust.value / 3.0
        return ret_score * 0.5 + imp * 0.35 + trust_w * 0.15

    def __len__(self) -> int:
        return len(self.memories)

    def __repr__(self) -> str:
        return f"FadeMemLayer(β={self.beta_decay}, size={len(self)})"
