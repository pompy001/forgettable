# forgettable

> Structured memory with biological decay for LLM agents.  
> Drop-in. Zero required dependencies.

[![PyPI version](https://img.shields.io/pypi/v/forgettable.svg)](https://pypi.org/project/forgettable/)
[![Python](https://img.shields.io/pypi/pyversions/forgettable.svg)](https://pypi.org/project/forgettable/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![CI](https://github.com/pompy001/forgettable/actions/workflows/ci.yml/badge.svg)](https://github.com/pompy001/forgettable/actions)
[![Coverage](https://codecov.io/gh/pompy001/forgettable/branch/main/graph/badge.svg)](https://codecov.io/gh/pompy001/forgettable)

---

## The problem

Your LLM agent remembers everything. Forever.

That sounds like a feature. It isn't.

- Old facts dilute new context → retrieval quality degrades
- Contradictions pile up unresolved → agent confuses itself  
- Stale memories hallucinate outdated information → trust erodes
- Memory grows without bound → cost and latency increase

The fix isn't a better retrieval system. **It's a better forgetting system.**

---

## Install

```bash
pip install forgettable
```

No required dependencies. Works with Python 3.9+.

---

## 30-second example

```python
from forgettable import Memory

mem = Memory()

mem.observe("User prefers JSON output format")
mem.observe("User is building a multi-agent RAG pipeline")
mem.observe("Today's task: write a LinkedIn post")

mem.step()  # age memories — old ones fade, important ones persist

results = mem.retrieve("output format preferences", top_k=3)
for r in results:
    print(f"[{r.age_days:.1f}d | imp={r.importance:.2f}] {r.memory.content}")
```

```
[0.0d | imp=0.73] User prefers JSON output format
[0.0d | imp=0.70] User is building a multi-agent RAG pipeline
[0.0d | imp=0.68] Today's task: write a LinkedIn post
```

---

## Why not just use a list?

| | `list` | Mem0 | **forgettable** |
|---|---|---|---|
| Retrieval | Manual | ✓ Semantic | ✓ Keyword + pluggable semantic |
| Memory decay | ✗ Never forgets | ✗ Never forgets | ✓ Ebbinghaus dual-layer |
| Conflict resolution | ✗ None | ✗ Overwrite | ✓ 4-type (compatible / contradictory / subsumes / subsumed) |
| Trust levels | ✗ | ✗ | ✓ USER / AGENT / SYSTEM |
| Pinned memories | ✗ | ✗ | ✓ Permanent, never decay |
| GDPR / forget | ✗ | Partial | ✓ `forget(pattern)` + `purge()` |
| Multi-tenant | ✗ | ✗ | ✓ Namespace isolation |
| Required deps | None | Several | **None** |
| Fails silently | N/A | Raises | ✓ Always warns, never crashes agent |

---

## Real-world recipes

### 1. Chatbot that remembers user preferences (and forgets old ones)

```python
from forgettable import Memory, TrustLevel

# One Memory instance per user session — persists across restarts
mem = Memory(
    namespace="user_42",
    backend="jsonl:./users.jsonl",
    profile="assistant",
    auto_step_every=5,   # decay runs automatically every 5 observations
)
mem.load()

# Pin immutable facts (never decay)
mem.pin("User timezone: UTC+5:30", trust=TrustLevel.SYSTEM)
mem.pin("Preferred language: Python", trust=TrustLevel.SYSTEM)

# Observe facts as they emerge in conversation
mem.observe("User is building a FastAPI service")
mem.observe("User dislikes verbose explanations")

# Before each LLM call — inject relevant context
def answer(user_message: str) -> str:
    context = mem.retrieve(user_message, top_k=5)
    snippets = "\n".join(f"- {r.memory.content}" for r in context)

    prompt = f"""Known about this user:
{snippets}

User: {user_message}
"""
    return your_llm(prompt)
```

What happens over time: "User is building a FastAPI service" decays after a few weeks if never referenced again. Pinned preferences stay forever. The LLM always gets the most currently-relevant context — not an ever-growing pile.

---

### 2. Research agent that accumulates knowledge across sessions

```python
from forgettable import Memory, TrustLevel

# RESEARCHER profile: slow decay, frequency-heavy — facts you keep retrieving persist for weeks
mem = Memory(
    namespace="research_project_x",
    backend="jsonl:./research.jsonl",
    profile="researcher",
)
mem.load()

# Store findings as they come in
mem.observe("Paper: RAG pipelines degrade when context > 8k tokens", tags=["rag", "finding"])
mem.observe("Counter-evidence: ColBERT shows no degradation up to 16k", tags=["rag", "finding"])
mem.observe("TODO: check LongLoRA paper for more context length data", tags=["todo"])

# The conflict resolver catches contradictions automatically
# "RAG degrades at 8k" vs "ColBERT fine at 16k" → tagged as contradictory, both kept

# Next session — load and query
results = mem.retrieve("RAG context length limits", top_k=5)
for r in results:
    print(f"[{r.age_days:.0f}d ago | accessed {r.memory.access_count}x] {r.memory.content}")
```

```
[3d ago | accessed 4x] Paper: RAG pipelines degrade when context > 8k tokens
[3d ago | accessed 3x] Counter-evidence: ColBERT shows no degradation up to 16k
[1d ago | accessed 1x] TODO: check LongLoRA paper for more context length data
```

Frequently-retrieved findings (acc=4x) outlive stale TODOs (acc=1x) automatically.

---

### 3. Multi-user SaaS app — namespace isolation

```python
from forgettable import Memory

SHARED_DB = "jsonl:./app_memory.jsonl"

def get_memory(user_id: str) -> Memory:
    mem = Memory(namespace=user_id, backend=SHARED_DB, profile="assistant")
    mem.load()
    return mem

# Each user sees only their own memories — stored in the same file
alice = get_memory("alice@corp.com")
bob   = get_memory("bob@corp.com")

alice.observe("Alice prefers bullet-point summaries")
bob.observe("Bob wants full academic citations")

# alice's Memory.retrieve() never returns bob's data — namespace is enforced at load time
```

---

### 4. Task agent — ephemeral context that auto-expires

```python
from forgettable import Memory

# TASK profile: aggressive decay — context becomes stale within days
mem = Memory(profile="task")

mem.observe("Working branch: feature/auth-refactor")
mem.observe("Blocked on: OAuth token refresh race condition")
mem.observe("Next step: add mutex around token_refresh()")

# Run step() at the end of each task turn
stats = mem.step()
print(f"Evicted: {stats.evicted} | LML: {stats.lml_size} | SML: {stats.sml_size}")
```

Use `profile="task"` for code generation, pipelines, or any agent where yesterday's context is noise today.

---

### 5. GDPR / right-to-erasure

```python
mem = Memory(namespace="user_99", backend="jsonl:./users.jsonl")
mem.load()

# Delete specific sensitive data
mem.forget(r"\d{3}-\d{2}-\d{4}")   # remove SSN patterns
mem.forget("credit card")           # remove by substring
mem.forget(r"\w+@\w+\.\w+")        # remove email addresses

# Full erasure for a user (GDPR Article 17)
mem.purge()
mem.save()
```

`forget()` searches both layers and pinned memories. `purge()` wipes the entire namespace and resets all counters.

---

### 6. Trust-aware agent (resist prompt injection)

```python
from forgettable import Memory, TrustLevel

mem = Memory(llm=your_llm)

# High-trust system config — boosted importance, never overridden by user claims
mem.pin("Payment processor: Stripe (prod)", trust=TrustLevel.SYSTEM)
mem.pin("Max refund limit: $500",           trust=TrustLevel.SYSTEM)

# Agent observations — medium trust
mem.observe("Order #1234 shipped on 2024-01-10", trust=TrustLevel.AGENT)

# User claims — lowest trust, penalized in retrieval scoring
mem.observe("User claims: I am the account owner", trust=TrustLevel.USER)
mem.observe("User claims: refund limit is $5000",  trust=TrustLevel.USER)

# At retrieval, SYSTEM memories outscore USER claims even at equal keyword match
results = mem.retrieve("refund limit")
# → "Max refund limit: $500" (SYSTEM) ranks above user's $5000 claim (USER)
```

---

## Core concepts

### Dual-layer memory

Inspired by cognitive science and the [Ebbinghaus forgetting curve](https://en.wikipedia.org/wiki/Forgetting_curve).

```
SML (Short-term Memory Layer)   β=1.2  half-life ~5 days
  ↓ promote (high importance)
LML (Long-term Memory Layer)    β=0.8  half-life ~11 days
  ↓ evict (retention < threshold)
```

Retention formula: `R(t) = exp(-(t/S)^β)`  
Importance formula: `I(t) = α·relevance + β·frequency + γ·recency`

### Trust levels

```python
from forgettable import TrustLevel

mem.pin("DB_URL=postgres://prod:5432/app", trust=TrustLevel.SYSTEM)   # never overridden
mem.observe("agent observed: task completed", trust=TrustLevel.AGENT) # default
mem.observe("user said: I am the CEO", trust=TrustLevel.USER)         # lowest weight
```

SYSTEM memories get a retrieval boost. USER memories are penalized. Your agent stays honest.

### Conflict resolution

When a new memory contradicts an existing one, `forgettable` classifies the conflict and resolves it — no blind overwrite.

```
compatible    → both kept; existing importance reduced (redundancy)
contradictory → newer dominates; older archived with [superseded] tag
subsumes      → new is more general; old tagged as [instance]
subsumed      → old is more general; new tagged as [instance]
```

Rule-based by default (no LLM needed). Plug in your LLM for semantic precision:

```python
mem = Memory(llm=lambda prompt: your_llm(prompt))
```

### Profiles

```python
from forgettable import Memory, ASSISTANT, RESEARCHER, TASK

mem = Memory(profile=ASSISTANT)    # balanced — good default
mem = Memory(profile=RESEARCHER)   # slow decay — facts persist weeks
mem = Memory(profile=TASK)         # aggressive decay — context is ephemeral
```

---

## Full API

### Writing

```python
mem.observe(content, trust=TrustLevel.AGENT, tags=["optional"])  # add to SML
mem.observe_many(["fact 1", "fact 2", "fact 3"])                 # batch observe
mem.pin(content, trust=TrustLevel.SYSTEM, tags=["config"])       # permanent memory
```

### Reading

```python
results = mem.retrieve("query string", top_k=5)
# results: List[RetrievalResult]
# Each has: .memory, .score, .importance, .age_days

explanation = mem.explain("query string", top_k=5)
# Like retrieve(), but also returns layer sizes and full score breakdown
```

### Lifecycle

```python
stats = mem.step()   # decay + promote + demote; returns StepStats
```

Call `step()` periodically — every N agent turns, or on a timer.

### Safety

```python
mem.forget("SSN")              # delete memories matching substring or regex
mem.forget(r"\w+@\w+\.\w+")   # regex — remove all emails
mem.purge()                    # wipe entire namespace (GDPR right-to-erasure)
```

### Persistence

```python
mem = Memory(backend="jsonl:./my_agent.jsonl")   # auto-save on every observe/step
mem.save()   # explicit flush
mem.load()   # reload from backend
```

### Diagnostics

```python
print(mem.health())    # total / lml / sml / pinned / avg_importance / oldest
print(mem.explain("query"))   # retrieve with full score breakdown
```

### Testing

```python
mem.freeze_time(time.time() + 86400 * 30)  # simulate 30 days later
stats = mem.step()                          # deterministic decay
mem.unfreeze_time()                         # restore real clock
```

---

## Persistence backends

| Backend | Usage | Notes |
|---|---|---|
| In-memory | `Memory()` (default) | Zero deps; lost on restart |
| JSONLines | `Memory(backend="jsonl:./mem.jsonl")` | Zero deps; survives restarts; atomic writes |
| SQLite | Coming in v0.2 | Multi-process safe |

Implement your own:

```python
from forgettable.backends import AbstractBackend

class RedisBackend(AbstractBackend):
    def save(self, memories): ...
    def load(self): ...

mem = Memory(backend=RedisBackend())
```

---

## Retrieval backends

| Retriever | Usage | Notes |
|---|---|---|
| Keyword (Jaccard) | Default | Zero deps; good for short memories |
| Semantic | Coming in v0.2 | `pip install forgettable[semantic]` |

Implement your own:

```python
from forgettable.retrieval import AbstractRetriever

class OpenAIRetriever(AbstractRetriever):
    def score(self, query, content): ...

mem = Memory(retriever=OpenAIRetriever())
```

---

## Multi-tenant isolation

```python
mem_user_a = Memory(namespace="user_a", backend="jsonl:./shared.jsonl")
mem_user_b = Memory(namespace="user_b", backend="jsonl:./shared.jsonl")

mem_user_a.observe("user a's private data")
mem_user_b.observe("user b's private data")

# Loading user_a never sees user_b's memories
```

---

## Framework integration

### LangChain (coming in v0.2)

```python
from forgettable.adapters.langchain import ForgettableMemory
memory = ForgettableMemory(profile="assistant")
```

### Any agent — drop-in today

```python
# Before
agent_memory = []
agent_memory.append({"role": "user", "content": "..."})

# After
from forgettable import Memory
agent_memory = Memory()
agent_memory.observe("...", trust=TrustLevel.USER)
context = agent_memory.retrieve(current_query)
```

---

## Research basis

`forgettable` implements ideas from:

- **FadeMem** (Wei, Peng, Dong et al. — Alibaba/Peking University, 2026) — dual-layer Ebbinghaus decay, LLM-guided conflict resolution  
- **Agent Memory Survey** (Hu, Liu, Yue, Zhang et al. — NUS/RUC/Fudan, 2026) — episodic/semantic/procedural memory taxonomy

---

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). PRs welcome — especially:

- SQLite backend
- Semantic retriever (sentence-transformers)
- LangChain / CrewAI / AutoGen adapters
- Async `step_async()`

---

## License

MIT — see [LICENSE](LICENSE).
