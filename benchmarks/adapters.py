"""Adapter protocol — one thin wrapper per library under test.

Every library is driven through the same five calls, so the only thing that
differs between runs is the retention policy itself.
"""

from __future__ import annotations

import os as _os
import sys as _sys
from typing import Set


class PolicyAdapter:
    """Interface each library must satisfy to be benchmarked."""

    name: str = "unnamed"
    version: str = "unknown"

    #: True only for variants that are allowed to read the ground-truth `kind`.
    #: Such variants are oracle-assisted upper bounds, never fair comparisons.
    uses_oracle: bool = False

    def observe(self, fact_id: str, content: str, at_day: float, kind: str = "") -> None:
        """
        Record a new fact at simulated day `at_day`.

        `kind` is the corpus's ground-truth label. Reading it leaks the answer —
        a policy that keeps everything labelled "durable" scores perfectly without
        implementing any retention logic at all. Only adapters that set
        `uses_oracle = True`, and are reported as upper bounds, may use it.
        """
        raise NotImplementedError

    def access(self, fact_id: str, at_day: float) -> None:
        """Reinforce a fact — the agent used it at `at_day`."""
        raise NotImplementedError

    def advance_to(self, day: float) -> None:
        """Move simulated time to `day`, running whatever decay the policy does."""
        raise NotImplementedError

    def live_ids(self) -> Set[str]:
        """Fact ids the policy is still holding."""
        raise NotImplementedError

    def live_bytes(self) -> int:
        """Approximate bytes of retained content."""
        raise NotImplementedError


class ForgettableAdapter(PolicyAdapter):
    """
    forgettable — dual-layer stretched-exponential decay.

    Note: liveness is read from the layer objects directly. forgettable has no
    public snapshot accessor yet; adding one is tracked as a follow-up so that
    this adapter does not need private attributes.
    """

    name = "forgettable"

    def __init__(self, profile: str = "assistant", pin_kinds: tuple = (), **kwargs):
        import forgettable
        from forgettable import Memory

        self.version = forgettable.__version__
        self.profile = profile
        self.pin_kinds = tuple(pin_kinds)
        self.uses_oracle = bool(pin_kinds)
        self.name = f"forgettable[{profile}]"
        if self.uses_oracle:
            # Oracle-assisted: pinning by ground-truth kind presumes you already
            # know which facts are permanent. Reported as a ceiling, not a score.
            self.name += f"+pinned-oracle[{'+'.join(self.pin_kinds)}]"
        self._mem = Memory(profile=profile, **kwargs)
        self._units = {}   # fact_id -> MemoryUnit
        self._day = 0.0
        self.steps_taken = 0
        self._epoch = 1_700_000_000.0   # fixed epoch: runs are reproducible
        self._mem.freeze_time(self._epoch)

    def _at(self, day: float) -> float:
        return self._epoch + day * 86_400

    def observe(self, fact_id: str, content: str, at_day: float, kind: str = "") -> None:
        self._mem.freeze_time(self._at(at_day))
        if kind in self.pin_kinds:
            unit = self._mem.pin(content)
        else:
            unit = self._mem.observe(content)
        if unit is not None:
            self._units[fact_id] = unit

    def access(self, fact_id: str, at_day: float) -> None:
        unit = self._units.get(fact_id)
        if unit is not None:
            unit.access(now=self._at(at_day))

    def advance_to(self, day: float) -> None:
        """Step once per simulated day.

        Eviction is only evaluated when step() runs, so a policy stepped once per
        checkpoint gets to skip over the days when its memories would have died.
        Every adapter must therefore advance at the same granularity.
        """
        while self._day < day:
            self._day += 1
            self._mem.freeze_time(self._at(self._day))
            self._mem.step()
            self.steps_taken += 1
        self._mem.freeze_time(self._at(day))
        self._day = max(self._day, day)

    def _resident_ids(self) -> Set[str]:
        m = self._mem
        return {u.id for u in (m._lml.memories + m._sml.memories + m._pinned)}

    def live_ids(self) -> Set[str]:
        resident = self._resident_ids()
        return {fid for fid, unit in self._units.items() if unit.id in resident}

    def live_bytes(self) -> int:
        resident = self._resident_ids()
        return sum(
            len(unit.content.encode("utf-8"))
            for unit in self._units.values()
            if unit.id in resident
        )


class MemoryDecayEngineAdapter(PolicyAdapter):
    """
    memory-decay-engine (Emmimal P Alexander, MIT) — turn-based exponential decay
    with non-linear recall reinforcement:  Ret = e^(-t/S),  S *= 1 + ln(1 + recalls)

    Two engines ship in one module; both are exposed here:
      engine="ebbinghaus"  EbbinghausMemoryEngine, the library's own policy
      engine="recency"     RecencyOnlyBaseline, the naive sliding window it argues against

    The library counts logical turns and never wall-clock time, so mapping our
    day-based corpus onto it is a declared modelling choice: `turns_per_day`,
    default 1.0. It appears in the policy name so no chart can hide it.

    Defaults are the library's own documented configuration (eviction_threshold=0.20,
    baseline_stability=8.0, window_size=15). Its README notes those were swept for one
    session shape, so treat cross-corpus results accordingly.
    """

    name = "memory-decay-engine"

    _VENDOR = _os.path.join(_os.path.dirname(__file__), "vendor", "memory-decay-engine")

    @classmethod
    def source_path(cls) -> str:
        return _os.environ.get("MEMORY_DECAY_ENGINE_PATH", cls._VENDOR)

    @classmethod
    def source_available(cls) -> bool:
        return _os.path.isfile(_os.path.join(cls.source_path(), "memory_engine.py"))

    def __init__(self, engine: str = "ebbinghaus", turns_per_day: float = 1.0, **params):
        path = self.source_path()
        if not self.source_available():
            raise RuntimeError(
                f"memory-decay-engine source not found at {path}. "
                "Run benchmarks/fetch_vendor.sh, or set MEMORY_DECAY_ENGINE_PATH."
            )
        if path not in _sys.path:
            _sys.path.insert(0, path)
        from memory_engine import EbbinghausMemoryEngine, RecencyOnlyBaseline

        self.engine_kind = engine
        self.turns_per_day = turns_per_day
        self.version = self._read_pinned_revision(path)
        self.name = f"memory-decay-engine[{engine}, {turns_per_day}turns/day]"

        if engine == "ebbinghaus":
            self._engine = EbbinghausMemoryEngine(**params)
        elif engine == "recency":
            self._engine = RecencyOnlyBaseline(**params)
        else:
            raise ValueError(f"unknown engine {engine!r}; use 'ebbinghaus' or 'recency'")

        self._contents = {}
        self._day = 0.0
        self.steps_taken = 0

    @staticmethod
    def _read_pinned_revision(path: str) -> str:
        head = _os.path.join(path, ".git", "HEAD")
        if _os.path.isfile(head):
            try:
                return open(head).read().strip()[:12]
            except OSError:
                pass
        return "vendored@ebdef65"

    def _turn(self, day: float) -> int:
        return int(round(day * self.turns_per_day))

    def observe(self, fact_id: str, content: str, at_day: float, kind: str = "") -> None:
        # `is_foundational` is recorded by the library but never read by its eviction
        # logic, so passing the ground-truth kind here would leak nothing. We pass
        # False regardless, to keep the adapter oracle-free by construction.
        self._engine.register(fact_id, content, self._turn(at_day), False)
        self._contents[fact_id] = content

    def access(self, fact_id: str, at_day: float) -> None:
        self._engine.recall(fact_id, self._turn(at_day))

    def advance_to(self, day: float) -> None:
        while self._day < day:
            self._day += 1
            self._engine.step(self._turn(self._day))
            self.steps_taken += 1
        self._day = max(self._day, day)

    def live_ids(self) -> Set[str]:
        return set(self._engine.store.keys())

    def live_bytes(self) -> int:
        return sum(
            len(self._contents[fid].encode("utf-8"))
            for fid in self._engine.store
            if fid in self._contents
        )
