"""In-memory backend — default, zero deps, no persistence across restarts."""

from __future__ import annotations

from typing import List

from forgettable.backends.base import AbstractBackend
from forgettable.unit import MemoryUnit


class MemoryBackend(AbstractBackend):
    """Holds a reference snapshot. Process-local only — data is lost on restart."""

    def __init__(self) -> None:
        self._store: List[MemoryUnit] = []

    def save(self, memories: List[MemoryUnit]) -> None:
        self._store = list(memories)

    def load(self) -> List[MemoryUnit]:
        return list(self._store)

    def clear(self) -> None:
        self._store = []
