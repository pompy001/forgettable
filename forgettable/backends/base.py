"""Abstract backend interface for memory persistence."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from forgettable.unit import MemoryUnit


class AbstractBackend(ABC):
    """
    Pluggable persistence backend.

    Implement this to add support for SQLite, Redis, Postgres, etc.
    Backends only handle serialization/deserialization — the Memory
    class owns all business logic.
    """

    @abstractmethod
    def save(self, memories: List[MemoryUnit]) -> None:
        """Persist the full current memory list. Called automatically on observe() and step()."""

    @abstractmethod
    def load(self) -> List[MemoryUnit]:
        """Load and return all persisted memories. Called on Memory.load()."""

    def clear(self) -> None:
        """Optional: wipe all persisted data (used by purge()). Override if supported."""
