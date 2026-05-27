"""
forgettable — structured memory with biological decay for LLM agents.

Quick start:

    from forgettable import Memory, TrustLevel

    mem = Memory()
    mem.observe("User prefers JSON output")
    mem.observe("User is building a RAG pipeline")

    results = mem.retrieve("output format preferences")
    for r in results:
        print(f"[{r.age_days:.1f}d | imp={r.importance:.2f}] {r.memory.content}")
"""

from forgettable.memory import (
    ExplainResult,
    HealthStats,
    Memory,
    RetrievalResult,
    StepStats,
)
from forgettable.profiles import ASSISTANT, RESEARCHER, TASK, Profile
from forgettable.unit import MemoryUnit, TrustLevel

__version__ = "0.1.0"
__all__ = [
    # Core
    "Memory",
    "MemoryUnit",
    "TrustLevel",
    # Profiles
    "Profile",
    "ASSISTANT",
    "RESEARCHER",
    "TASK",
    # Return types
    "RetrievalResult",
    "StepStats",
    "HealthStats",
    "ExplainResult",
]
