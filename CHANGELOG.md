# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

---

## [Unreleased]

### Planned
- `SQLiteBackend` — multi-process safe persistence
- LangChain adapter (`forgettable.adapters.langchain`)
- CrewAI adapter (`forgettable.adapters.crewai`)
- Async `step_async()` for non-blocking decay cycles
- Namespace-level `purge()` for GDPR compliance

---

## [0.2.0] - 2026-09-06

### Added
- `SemanticRetriever` — embedding-based relevance scoring via sentence-transformers, with
  cosine similarity clamped to [0, 1] and per-text embedding cache. Finds meaning-level
  matches `KeywordRetriever` cannot ("car" ↔ "automobile"). Accepts any `encoder` callable,
  so OpenAI/Cohere embeddings or a test stub can be substituted for sentence-transformers.
  Install with `pip install forgettable[semantic]`.
- Exported `SemanticRetriever` from `forgettable.retrieval`.

### Fixed
- `pyproject.toml` `[project.urls]` pointed at `github.com/yourusername/forgettable`, so every
  link on the PyPI page 404'd. Now points at `github.com/pompy001/forgettable`.
- `keyword.py` docstring and the `semantic` optional-dependency extra both instructed users to
  import `forgettable.retrieval.semantic`, which did not exist — `ModuleNotFoundError`. The
  module now ships.

### Notes
- `__version__` and the `pyproject.toml` version are now covered by a test; they had no guard
  against drifting apart.

---

## [0.1.0] - 2026-05-28

### Added
- `MemoryUnit` — individual memory with Ebbinghaus retention curve and 3-factor importance scoring (`relevance × frequency × recency`)
- `TrustLevel` — enum (`USER / AGENT / SYSTEM`) weighting retrieved memories by source credibility
- `FadeMemLayer` — memory tier with configurable decay exponent β; sub-linear (LML, β=0.8) and super-linear (SML, β=1.2)
- `ConflictResolver` — classifies memory conflicts into 4 types (`compatible / contradictory / subsumes / subsumed`) with rule-based fallback (no LLM required) and optional LLM-guided mode
- `Profile` — preset decay configurations: `ASSISTANT`, `RESEARCHER`, `TASK`
- `Memory` — top-level class combining dual-layer decay, conflict resolution, retrieval, and lifecycle management
  - `observe(content, trust, tags)` — add memory to SML with optional conflict check
  - `observe_many(contents)` — batch ingestion
  - `pin(content, tag)` — permanent memory exempt from decay
  - `retrieve(query, top_k)` — importance-weighted retrieval across both layers + pinned
  - `explain(query, top_k)` — retrieve with full score breakdown for debugging
  - `step()` — one decay/promote/demote cycle; returns `StepStats`
  - `forget(pattern)` — delete memories matching a substring or regex
  - `health()` — memory system diagnostics (`HealthStats`)
  - `freeze_time(t)` / `unfreeze_time()` — deterministic testing support
  - `save()` / `load()` — explicit persistence
- `MemoryBackend` — in-memory backend (default, zero deps)
- `JSONLinesBackend` — file-based persistence, survives process restarts
- `KeywordRetriever` — Jaccard overlap retrieval (zero deps, default)
- `max_memories` cap with importance-ranked eviction
- `auto_step_every` — automatic decay cycle every N observations
- `namespace` — hard isolation for multi-tenant deployments
- All public methods fail silently with `RuntimeWarning` — memory errors never crash the agent

### Research basis
- FadeMem (Wei, Peng, Dong et al. — Alibaba/Peking U, arXiv 2601.18642v2)
- Agent Memory Survey (Hu, Liu, Yue, Zhang et al. — NUS/RUC/Fudan, 2026)
