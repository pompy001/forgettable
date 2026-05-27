"""
Conflict resolution between existing and incoming memories.

Two modes:
  1. Rule-based (default, zero deps) — fast, handles obvious cases
  2. LLM-guided (optional)          — handles nuanced semantic conflicts
"""

from __future__ import annotations

import re
from typing import Callable, List, Literal, Optional

from forgettable.unit import MemoryUnit

ConflictType = Literal["compatible", "contradictory", "subsumes", "subsumed", "duplicate"]

_LLM_PROMPT = """\
Classify the semantic relation between Memory A and Memory B.

Memory A (existing): {existing}
Memory B (new):      {new}

Respond with exactly one word:
  duplicate     — B and A say the same thing
  compatible    — B adds new detail; A and B coexist without contradiction
  contradictory — B directly contradicts A on the same fact
  subsumes      — B is a more general statement that includes A as a special case
  subsumed      — A is a more general statement that includes B as a special case
"""

# Negation word pairs for rule-based detection
_NEGATIONS = {
    "prefer": "avoid", "like": "dislike", "always": "never",
    "enable": "disable", "use": "avoid", "want": "avoid",
    "do": "don't", "will": "won't", "can": "can't",
}
_NEGATIONS.update({v: k for k, v in _NEGATIONS.items()})


class ConflictResolver:
    """
    Classifies and resolves conflicts between memory units.

    Parameters
    ----------
    llm_fn : optional callable(prompt: str) -> str
        LLM to use for conflict classification. If None, falls back to rule-based detection.
    similarity_fn : optional callable(a: str, b: str) -> float [0, 1]
        Similarity function to gate whether conflict check runs at all.
        Default: Jaccard word overlap.
    similarity_threshold : float
        Minimum similarity for conflict check to trigger. Default 0.25.
    """

    def __init__(
        self,
        llm_fn: Optional[Callable[[str], str]] = None,
        similarity_fn: Optional[Callable[[str, str], float]] = None,
        similarity_threshold: float = 0.25,
    ) -> None:
        self.llm_fn = llm_fn
        self.similarity_fn = similarity_fn or _jaccard
        self.similarity_threshold = similarity_threshold

    def should_check(self, existing: MemoryUnit, new_mem: MemoryUnit) -> bool:
        """Return True if the two memories are similar enough to warrant a conflict check."""
        return self.similarity_fn(existing.content, new_mem.content) >= self.similarity_threshold

    def classify(self, existing: MemoryUnit, new_mem: MemoryUnit) -> ConflictType:
        """Classify the conflict type. Uses LLM if available, falls back to rules."""
        if self.llm_fn:
            return self._classify_llm(existing, new_mem)
        return self._classify_rules(existing, new_mem)

    def resolve(
        self,
        existing: MemoryUnit,
        new_mem: MemoryUnit,
    ) -> List[MemoryUnit]:
        """
        Apply resolution strategy for the detected conflict type.
        Returns the list of memories to keep (in-place mutation of existing).
        """
        relation = self.classify(existing, new_mem)

        if relation == "duplicate":
            # Keep existing, boost its access count; discard new
            existing.access_count += 1
            existing.relevance = min(existing.relevance + 0.05, 1.0)
            return [existing]

        elif relation == "compatible":
            # Both survive; reduce existing importance slightly (redundancy penalty)
            existing.relevance = max(existing.relevance * 0.85, 0.1)
            return [existing, new_mem]

        elif relation == "contradictory":
            # Temporal suppression: newer dominates, older retained but flagged
            existing.relevance *= 0.15
            existing.content = f"[superseded] {existing.content}"
            return [existing, new_mem]

        elif relation == "subsumes":
            # new_mem is more general; existing becomes a specific instance
            existing.content = f"[instance] {existing.content}"
            existing.relevance *= 0.9
            return [existing, new_mem]

        else:  # subsumed
            # existing is more general; boost it, new_mem tagged as instance
            existing.relevance = min(existing.relevance * 1.15, 1.0)
            new_mem.content = f"[instance] {new_mem.content}"
            return [existing, new_mem]

    # ------------------------------------------------------------------
    # Private
    # ------------------------------------------------------------------

    def _classify_llm(self, existing: MemoryUnit, new_mem: MemoryUnit) -> ConflictType:
        prompt = _LLM_PROMPT.format(existing=existing.content, new=new_mem.content)
        try:
            raw = self.llm_fn(prompt).strip().lower()  # type: ignore[misc]
            valid: tuple = ("duplicate", "compatible", "contradictory", "subsumes", "subsumed")
            if raw in valid:
                return raw  # type: ignore[return-value]
        except Exception:
            pass
        return self._classify_rules(existing, new_mem)  # fallback

    def _classify_rules(self, existing: MemoryUnit, new_mem: MemoryUnit) -> ConflictType:
        a = existing.content.lower()
        b = new_mem.content.lower()

        # Exact or near-duplicate
        if _jaccard(a, b) > 0.85:
            return "duplicate"

        # Negation-based contradiction detection
        words_a = set(a.split())
        words_b = set(b.split())
        for word, negated in _NEGATIONS.items():
            if word in words_a and negated in words_b:
                return "contradictory"
            if negated in words_a and word in words_b:
                return "contradictory"

        # Superset heuristic: one is a substring of the other
        if a.strip() in b:
            return "subsumed"   # existing is more specific; b subsumes it
        if b.strip() in a:
            return "subsumes"   # new_mem is more specific; a subsumes it

        return "compatible"


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def _jaccard(a: str, b: str) -> float:
    """Jaccard word overlap in [0, 1]."""
    wa = set(re.sub(r"[^\w\s]", "", a.lower()).split())
    wb = set(re.sub(r"[^\w\s]", "", b.lower()).split())
    if not wa or not wb:
        return 0.0
    return len(wa & wb) / len(wa | wb)
