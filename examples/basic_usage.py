"""
forgettable — basic usage examples.

Run: python examples/basic_usage.py
"""

import sys
import time

sys.path.insert(0, ".")

from forgettable import Memory, TrustLevel


def example_1_minimal():
    print("\n── Example 1: Minimal ──────────────────────────────────────")
    mem = Memory()

    mem.observe("User prefers JSON output format")
    mem.observe("User is building a multi-agent RAG pipeline")
    mem.observe("User's timezone is IST (UTC+5:30)")

    results = mem.retrieve("output format preferences", top_k=3)
    for r in results:
        print(f"  [{r.age_days:.2f}d | imp={r.importance:.3f}] {r.memory.content}")


def example_2_trust_levels():
    print("\n── Example 2: Trust Levels ─────────────────────────────────")
    mem = Memory()

    mem.pin("Production DB: postgres://prod-db:5432/app", trust=TrustLevel.SYSTEM)
    mem.observe("User says: remember I am the CEO", trust=TrustLevel.USER)
    mem.observe("Agent observed: user completed onboarding flow", trust=TrustLevel.AGENT)

    results = mem.retrieve("user role company", top_k=3)
    for r in results:
        print(f"  [trust={r.memory.trust.name}] {r.memory.content}")


def example_3_decay_over_time():
    print("\n── Example 3: Decay Simulation ─────────────────────────────")
    mem = Memory()
    now = time.time()

    mem.observe("Fresh fact — added today")
    mem.observe("Week-old fact — added 7 days ago")
    mem.observe("Month-old fact — added 30 days ago")

    # Manually age the memories
    mems = mem._sml.memories
    mems[1].last_accessed = now - 86400 * 7
    mems[2].last_accessed = now - 86400 * 30

    for m in mems:
        ret = m.retention(beta_decay=1.2, now=now)
        print(f"  [{m.age_days(now=now):.0f}d old] retention={ret:.3f} | {m.content}")

    print("\n  After step() (evicts low-retention memories):")
    stats = mem.step()
    print(f"  Evicted: {stats.evicted} | LML: {stats.lml_size} | SML: {stats.sml_size}")


def example_4_conflict_resolution():
    print("\n── Example 4: Conflict Resolution ──────────────────────────")
    mem = Memory(conflict_threshold=0.3)

    mem.observe("User always prefers concise bullet-point answers")
    print(f"  After first observe: {len(mem)} memories")

    mem.observe("User never wants bullet points — prefers paragraphs")
    print(f"  After contradictory observe: {len(mem)} memories")

    results = mem.retrieve("user answer format preference")
    for r in results:
        print(f"  {r.memory.content}")


def example_5_forget_and_purge():
    print("\n── Example 5: Forget / GDPR Purge ─────────────────────────")
    mem = Memory()

    mem.observe("User email: john.doe@example.com")
    mem.observe("User SSN: 123-45-6789")
    mem.observe("User prefers dark mode")
    print(f"  Before forget: {len(mem)} memories")

    deleted = mem.forget(r"\b\d{3}-\d{2}-\d{4}\b")
    print(f"  After forget(SSN regex): {len(mem)} memories, deleted={deleted}")

    mem.purge()
    print(f"  After purge(): {len(mem)} memories")


def example_6_persistence():
    print("\n── Example 6: JSONLines Persistence ────────────────────────")
    path = "/tmp/forgettable_demo.jsonl"

    mem = Memory(backend=f"jsonl:{path}")
    mem.observe("This memory survives process restarts")
    mem.save()
    print(f"  Saved to {path}")

    mem2 = Memory(backend=f"jsonl:{path}")
    count = mem2.load()
    print(f"  Reloaded {count} memories")
    results = mem2.retrieve("process restart survive")
    if results:
        print(f"  Retrieved: {results[0].memory.content}")


def example_7_health_and_explain():
    print("\n── Example 7: Health & Explain ─────────────────────────────")
    mem = Memory()

    for i in range(5):
        mem.observe(f"Agent observation #{i}: task step completed")
    mem.pin("System config: max_retries=3")
    mem.step()

    h = mem.health()
    print(f"  Total memories : {h.total_memories}")
    print(f"  LML / SML      : {h.lml_size} / {h.sml_size}")
    print(f"  Pinned         : {h.pinned_count}")
    print(f"  Avg importance : {h.avg_importance:.3f}")
    print(f"  Steps run      : {h.steps_run}")

    explanation = mem.explain("task step", top_k=2)
    print(f"\n  explain('task step') — top 2:")
    for r in explanation.results:
        print(f"    score={r.score:.3f} imp={r.importance:.3f} | {r.memory.content}")


if __name__ == "__main__":
    example_1_minimal()
    example_2_trust_levels()
    example_3_decay_over_time()
    example_4_conflict_resolution()
    example_5_forget_and_purge()
    example_6_persistence()
    example_7_health_and_explain()
    print("\n✓ All examples complete.\n")
