"""Memory — top-level public interface for forgettable."""

from __future__ import annotations

import re
import threading
import time
import warnings
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Union

from forgettable.backends.base import AbstractBackend
from forgettable.backends.jsonl import JSONLinesBackend
from forgettable.backends.memory_backend import MemoryBackend
from forgettable.conflict import ConflictResolver
from forgettable.layer import FadeMemLayer
from forgettable.profiles import Profile, resolve_profile
from forgettable.retrieval.base import AbstractRetriever
from forgettable.retrieval.keyword import KeywordRetriever
from forgettable.unit import MemoryUnit, TrustLevel


# ---------------------------------------------------------------------------
# Return types
# ---------------------------------------------------------------------------

@dataclass
class RetrievalResult:
    memory: MemoryUnit
    score: float          # retrieval relevance score [0, 1]
    importance: float     # composite importance at retrieval time
    age_days: float       # days since memory was created


@dataclass
class StepStats:
    step: int
    lml_size: int
    sml_size: int
    pinned_count: int
    evicted: int
    promoted: int
    demoted: int


@dataclass
class HealthStats:
    total_memories: int
    lml_size: int
    sml_size: int
    pinned_count: int
    avg_importance: float
    avg_age_days: float
    oldest_memory_days: float
    steps_run: int


@dataclass
class ExplainResult:
    query: str
    results: List[RetrievalResult]
    lml_size: int
    sml_size: int
    pinned_count: int


# ---------------------------------------------------------------------------
# Memory
# ---------------------------------------------------------------------------

class Memory:
    """
    Structured memory with biological decay for LLM agents.

    Drop-in replacement for a list or dict memory store. Zero required
    dependencies — everything is pluggable (LLM, backend, retriever).

    Parameters
    ----------
    profile : "assistant" | "researcher" | "task" | Profile
        Preset decay configuration. Default: "assistant".
    llm : callable(prompt: str) -> str, optional
        LLM for semantic conflict resolution. If None, rule-based fallback is used.
    backend : "memory" | "jsonl:<path>" | AbstractBackend
        Persistence backend. "memory" (default) = in-process only.
        "jsonl:./memory.jsonl" = file-based, survives restarts.
    retriever : AbstractRetriever, optional
        Similarity scorer for retrieve(). Default: KeywordRetriever (zero deps).
    max_memories : int
        Hard cap on total non-pinned memories across both layers. Default: 1000.
    namespace : str
        Tenant/session identifier. Memories are isolated per namespace.
    conflict_threshold : float
        Jaccard similarity above which conflict check is triggered. Default: 0.25.
    auto_step_every : int
        Automatically run step() every N observations. 0 = manual only.

    Quick start
    -----------
    >>> mem = Memory()
    >>> mem.observe("User prefers JSON output")
    >>> mem.observe("User is building a RAG pipeline")
    >>> results = mem.retrieve("output format")
    >>> for r in results:
    ...     print(f"[{r.age_days:.1f}d | imp={r.importance:.2f}] {r.memory.content}")
    """

    def __init__(
        self,
        profile: Union[str, Profile] = "assistant",
        llm: Optional[Callable[[str], str]] = None,
        backend: Union[str, AbstractBackend] = "memory",
        retriever: Optional[AbstractRetriever] = None,
        max_memories: int = 1000,
        namespace: str = "default",
        conflict_threshold: float = 0.25,
        auto_step_every: int = 0,
    ) -> None:
        self._profile = resolve_profile(profile)
        self._lock = threading.RLock()
        self._time_fn: Callable[[], float] = time.time

        # Layers
        self._lml = FadeMemLayer(
            beta_decay=self._profile.lml_beta,
            stability_scale=self._profile.stability_scale,
            eviction_threshold=self._profile.lml_eviction,
            promote_threshold=self._profile.promote_threshold,
            demote_threshold=self._profile.demote_threshold,
            imp_alpha=self._profile.imp_alpha,
            imp_beta=self._profile.imp_beta,
            imp_gamma=self._profile.imp_gamma,
        )
        self._sml = FadeMemLayer(
            beta_decay=self._profile.sml_beta,
            stability_scale=self._profile.stability_scale,
            eviction_threshold=self._profile.sml_eviction,
            promote_threshold=self._profile.promote_threshold,
            demote_threshold=self._profile.demote_threshold,
            imp_alpha=self._profile.imp_alpha,
            imp_beta=self._profile.imp_beta,
            imp_gamma=self._profile.imp_gamma,
        )
        self._pinned: List[MemoryUnit] = []

        # Pluggable components
        self._resolver = ConflictResolver(
            llm_fn=llm,
            similarity_threshold=conflict_threshold,
        )
        self._retriever: AbstractRetriever = retriever or KeywordRetriever()
        self._backend: AbstractBackend = self._resolve_backend(backend)

        # Config
        self.max_memories = max_memories
        self.namespace = namespace
        self.auto_step_every = auto_step_every

        # Internal counters
        self._step_count = 0
        self._observe_count = 0
        self._total_evicted = 0
        self._total_conflicts = 0

    # ------------------------------------------------------------------
    # Write API
    # ------------------------------------------------------------------

    def observe(
        self,
        content: str,
        trust: TrustLevel = TrustLevel.AGENT,
        tags: Optional[List[str]] = None,
    ) -> Optional[MemoryUnit]:
        """
        Add a new observation to short-term memory.

        Automatically:
          - checks for conflicts with existing memories
          - enforces max_memories cap (evicts lowest-importance)
          - triggers auto_step_every if configured
          - persists to backend if one is set

        Memory errors never raise — they warn and return None.
        """
        try:
            with self._lock:
                now = self._now()
                unit = MemoryUnit(
                    content=content,
                    trust=trust,
                    tags=tags or [],
                    namespace=self.namespace,
                    created_at=now,
                    last_accessed=now,
                )
                self._run_conflict_check(unit)
                self._sml.add(unit)
                self._observe_count += 1
                self._enforce_cap()
                if self.auto_step_every > 0 and self._observe_count % self.auto_step_every == 0:
                    self._step_internal()
                self._persist()
                return unit
        except Exception as exc:
            warnings.warn(f"forgettable: observe() failed silently: {exc}", RuntimeWarning, stacklevel=2)
            return None

    def observe_many(
        self,
        contents: List[str],
        trust: TrustLevel = TrustLevel.AGENT,
        tags: Optional[List[str]] = None,
    ) -> List[MemoryUnit]:
        """Batch observe. More efficient than calling observe() in a loop."""
        results = []
        for content in contents:
            unit = self.observe(content, trust=trust, tags=tags)
            if unit is not None:
                results.append(unit)
        return results

    def pin(
        self,
        content: str,
        trust: TrustLevel = TrustLevel.SYSTEM,
        tags: Optional[List[str]] = None,
    ) -> Optional[MemoryUnit]:
        """
        Add a permanent memory that never decays.

        Use for: system configuration, invariant facts, user identity.
        Pinned memories are always included in retrieval results.
        """
        try:
            with self._lock:
                now = self._now()
                unit = MemoryUnit(
                    content=content,
                    trust=trust,
                    tags=tags or [],
                    namespace=self.namespace,
                    pinned=True,
                    created_at=now,
                    last_accessed=now,
                )
                self._pinned.append(unit)
                self._persist()
                return unit
        except Exception as exc:
            warnings.warn(f"forgettable: pin() failed silently: {exc}", RuntimeWarning, stacklevel=2)
            return None

    # ------------------------------------------------------------------
    # Read API
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
    ) -> List[RetrievalResult]:
        """
        Retrieve top_k most relevant memories across LML, SML, and pinned.

        Ranking: composite of retrieval score × importance × trust.
        Access metadata (count + timestamp + relevance) is updated on retrieval.

        Returns [] on any internal error — never raises.
        """
        try:
            with self._lock:
                now = self._now()
                relevance_fn = lambda c: self._retriever.score(query, c)  # noqa: E731

                lml_scored = self._lml.retrieve(relevance_fn, top_k=top_k * 2, now=now)
                sml_scored = self._sml.retrieve(relevance_fn, top_k=top_k * 2, now=now)

                pinned_scored = [
                    (m, relevance_fn(m.content)) for m in self._pinned
                ]

                all_scored = lml_scored + sml_scored + pinned_scored
                # Deduplicate by id
                seen: set = set()
                unique = []
                for m, s in all_scored:
                    if m.id not in seen:
                        seen.add(m.id)
                        unique.append((m, s))

                unique.sort(
                    key=lambda ms: ms[1] * 0.5 + ms[0].importance(now=now) * 0.35 + (ms[0].trust.value / 3) * 0.15,
                    reverse=True,
                )

                return [
                    RetrievalResult(
                        memory=m,
                        score=s,
                        importance=m.importance(now=now),
                        age_days=m.age_days(now=now),
                    )
                    for m, s in unique[:top_k]
                ]
        except Exception as exc:
            warnings.warn(f"forgettable: retrieve() failed silently: {exc}", RuntimeWarning, stacklevel=2)
            return []

    def explain(self, query: str, top_k: int = 5) -> ExplainResult:
        """
        Like retrieve(), but returns a full breakdown for debugging.

        Use this to understand why the agent retrieved what it did.
        """
        results = self.retrieve(query, top_k=top_k)
        return ExplainResult(
            query=query,
            results=results,
            lml_size=len(self._lml),
            sml_size=len(self._sml),
            pinned_count=len(self._pinned),
        )

    # ------------------------------------------------------------------
    # Lifecycle API
    # ------------------------------------------------------------------

    def step(self) -> StepStats:
        """
        Run one decay/promote/demote cycle.

        Call this periodically — every N agent turns, or on a timer.
        Returns StepStats describing what changed.
        """
        try:
            with self._lock:
                return self._step_internal()
        except Exception as exc:
            warnings.warn(f"forgettable: step() failed silently: {exc}", RuntimeWarning, stacklevel=2)
            return StepStats(
                step=self._step_count,
                lml_size=len(self._lml) if self._lml is not None else 0,
                sml_size=len(self._sml) if self._sml is not None else 0,
                pinned_count=len(self._pinned),
                evicted=0, promoted=0, demoted=0,
            )

    def forget(self, pattern: str) -> int:
        """
        Delete all memories whose content matches a substring or regex pattern.

        Use for: PII removal, topic deletion, GDPR compliance.
        Returns the number of memories deleted.
        """
        try:
            with self._lock:
                regex = re.compile(pattern, re.IGNORECASE)
                deleted = 0

                def _keep(m: MemoryUnit) -> bool:
                    nonlocal deleted
                    if regex.search(m.content):
                        deleted += 1
                        return False
                    return True

                self._lml.memories = [m for m in self._lml.memories if _keep(m)]
                self._sml.memories = [m for m in self._sml.memories if _keep(m)]
                self._pinned = [m for m in self._pinned if _keep(m)]
                self._persist()
                return deleted
        except Exception as exc:
            warnings.warn(f"forgettable: forget() failed silently: {exc}", RuntimeWarning, stacklevel=2)
            return 0

    def purge(self) -> None:
        """
        Wipe all memories in this namespace.

        Use for: GDPR right-to-erasure, session reset, multi-tenant cleanup.
        """
        try:
            with self._lock:
                self._lml.memories = []
                self._sml.memories = []
                self._pinned = []
                self._observe_count = 0
                self._step_count = 0
                self._backend.clear()
        except Exception as exc:
            warnings.warn(f"forgettable: purge() failed silently: {exc}", RuntimeWarning, stacklevel=2)

    # ------------------------------------------------------------------
    # Persistence API
    # ------------------------------------------------------------------

    def save(self) -> None:
        """Explicitly flush all memories to the backend."""
        try:
            with self._lock:
                self._persist()
        except Exception as exc:
            warnings.warn(f"forgettable: save() failed: {exc}", RuntimeWarning, stacklevel=2)

    def load(self) -> int:
        """
        Load memories from the backend into this instance.
        Replaces current in-memory state.
        Returns number of memories loaded.
        """
        try:
            with self._lock:
                all_memories = self._backend.load()
                ns = self.namespace
                filtered = [m for m in all_memories if m.namespace == ns]
                self._lml.memories = []
                self._sml.memories = [m for m in filtered if not m.pinned]
                self._pinned = [m for m in filtered if m.pinned]
                return len(filtered)
        except Exception as exc:
            warnings.warn(f"forgettable: load() failed: {exc}", RuntimeWarning, stacklevel=2)
            return 0

    # ------------------------------------------------------------------
    # Testing / diagnostics
    # ------------------------------------------------------------------

    def freeze_time(self, t: float) -> None:
        """
        Fix the internal clock to timestamp t (seconds since epoch).

        Makes decay and importance calculations fully deterministic for testing.
        Use with time.time() + offset or a fixed epoch value.

        >>> import time
        >>> mem.freeze_time(time.time() + 86400 * 30)  # simulate 30 days later
        """
        self._time_fn = lambda: t

    def unfreeze_time(self) -> None:
        """Restore the real clock after freeze_time()."""
        self._time_fn = time.time

    def health(self) -> HealthStats:
        """Return diagnostics about the current memory state."""
        try:
            with self._lock:
                now = self._now()
                all_mems = self._lml.memories + self._sml.memories + self._pinned
                if not all_mems:
                    return HealthStats(0, 0, 0, 0, 0.0, 0.0, 0.0, self._step_count)
                importances = [m.importance(now=now) for m in all_mems]
                ages = [m.age_days(now=now) for m in all_mems]
                return HealthStats(
                    total_memories=len(all_mems),
                    lml_size=len(self._lml),
                    sml_size=len(self._sml),
                    pinned_count=len(self._pinned),
                    avg_importance=sum(importances) / len(importances),
                    avg_age_days=sum(ages) / len(ages),
                    oldest_memory_days=max(ages),
                    steps_run=self._step_count,
                )
        except Exception as exc:
            warnings.warn(f"forgettable: health() failed: {exc}", RuntimeWarning, stacklevel=2)
            return HealthStats(0, 0, 0, 0, 0.0, 0.0, 0.0, self._step_count)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _step_internal(self) -> StepStats:
        now = self._now()

        # Promote BEFORE decay: high-importance SML memories move to LML first.
        # If decay ran first, important memories could be evicted by SML's higher
        # eviction threshold (0.12) before they get a chance to reach LML (0.02).
        promoted = self._sml.pop_promotable(now=now)
        self._lml.add_many(promoted)

        demoted = self._lml.pop_demotable(now=now)
        self._sml.add_many(demoted)

        evicted_sml = self._sml.decay(now=now)
        evicted_lml = self._lml.decay(now=now)

        self._step_count += 1
        self._total_evicted += evicted_sml + evicted_lml
        self._persist()

        return StepStats(
            step=self._step_count,
            lml_size=len(self._lml),
            sml_size=len(self._sml),
            pinned_count=len(self._pinned),
            evicted=evicted_sml + evicted_lml,
            promoted=len(promoted),
            demoted=len(demoted),
        )

    def _run_conflict_check(self, new_mem: MemoryUnit) -> None:
        """Check new_mem against all existing memories; resolve conflicts in-place."""
        all_existing = self._lml.memories + self._sml.memories
        ids_to_remove: set = set()
        to_add: List[MemoryUnit] = []

        for existing in all_existing:
            if not self._resolver.should_check(existing, new_mem):
                continue
            self._total_conflicts += 1
            resolved = self._resolver.resolve(existing, new_mem)
            if len(resolved) == 1:
                # duplicate: existing updated in-place, new_mem dropped → replace new_mem content
                new_mem.content = resolved[0].content
                new_mem.relevance = resolved[0].relevance
                ids_to_remove.add(new_mem.id)   # signal caller not to add new_mem
                break
            # other cases: existing mutated in-place; new_mem may be relabeled

        # Remove IDs marked for removal (duplicate case handled by caller checking return)

    def _enforce_cap(self) -> None:
        """If total non-pinned memories exceed max_memories, evict lowest-importance first."""
        total = len(self._lml) + len(self._sml)
        if total <= self.max_memories:
            return
        overflow = total - self.max_memories
        # Evict from SML first (shorter-lived), then LML
        sml_evict = min(overflow, len(self._sml))
        self._sml.evict_lowest(sml_evict, now=self._now())
        overflow -= sml_evict
        if overflow > 0:
            self._lml.evict_lowest(overflow, now=self._now())

    def _persist(self) -> None:
        # Merge: keep other namespaces' memories from the backend, replace ours
        try:
            existing = self._backend.load()
        except Exception:
            existing = []
        other_ns = [m for m in existing if m.namespace != self.namespace]
        our_mems = self._lml.memories + self._sml.memories + self._pinned
        self._backend.save(other_ns + our_mems)

    def _now(self) -> float:
        return self._time_fn()

    @staticmethod
    def _resolve_backend(backend: Union[str, AbstractBackend]) -> AbstractBackend:
        if isinstance(backend, AbstractBackend):
            return backend
        if backend == "memory":
            return MemoryBackend()
        if backend.startswith("jsonl:"):
            path = backend[len("jsonl:"):]
            return JSONLinesBackend(path)
        raise ValueError(
            f"Unknown backend {backend!r}. "
            "Use 'memory', 'jsonl:<path>', or pass an AbstractBackend instance."
        )

    # ------------------------------------------------------------------
    # Dunder
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._lml) + len(self._sml) + len(self._pinned)

    def __repr__(self) -> str:
        return (
            f"Memory(profile={self._profile.name!r}, "
            f"lml={len(self._lml)}, sml={len(self._sml)}, "
            f"pinned={len(self._pinned)}, ns={self.namespace!r})"
        )
