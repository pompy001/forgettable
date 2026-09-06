"""Tier A CLI — run every configured policy over the default corpus, emit JSON.

    python3 -m benchmarks.run_tier_a --out results/tier_a.json
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.adapters import ForgettableAdapter, MemoryDecayEngineAdapter
from benchmarks.corpus import CHECKPOINT_DAYS, DEFAULT_CORPUS
from benchmarks.runner import run_tier_a


def build_policies():
    """Every policy under test. Oracle variants are reported separately as ceilings."""
    policies = [
        ForgettableAdapter(profile="assistant"),
        ForgettableAdapter(profile="researcher"),
        ForgettableAdapter(profile="task"),
        ForgettableAdapter(profile="assistant", pin_kinds=("durable",)),
        ForgettableAdapter(profile="researcher", pin_kinds=("durable",)),
    ]
    if MemoryDecayEngineAdapter.source_available():
        policies += [
            MemoryDecayEngineAdapter(engine="ebbinghaus"),
            MemoryDecayEngineAdapter(engine="recency"),
        ]
    else:
        print("! memory-decay-engine not vendored — run benchmarks/fetch_vendor.sh", file=sys.stderr)
    return policies


def main() -> int:
    parser = argparse.ArgumentParser(description="Tier A decay-isolation benchmark")
    parser.add_argument("--out", default="results/tier_a.json", help="output JSON path")
    args = parser.parse_args()

    runs = []
    for adapter in build_policies():
        result = run_tier_a(adapter, DEFAULT_CORPUS, CHECKPOINT_DAYS)
        payload = result.to_dict()
        payload["profile"] = getattr(adapter, "profile", None)
        payload["uses_oracle"] = adapter.uses_oracle
        runs.append(payload)

    report = {
        "benchmark": "tier_a_decay_isolation",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "corpus": {
            "facts": len(DEFAULT_CORPUS.facts),
            "checkpoints": list(CHECKPOINT_DAYS),
            "kind_counts": {
                k: sum(1 for f in DEFAULT_CORPUS.facts if f.kind == k)
                for k in ("durable", "reinforced", "transient", "superseded")
            },
        },
        "runs": runs,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    header = f"{'policy':<44} {'oracle':>7} {'mean F1':>8} {'stale':>7}"
    print(header)
    print("-" * len(header))
    for r in sorted(runs, key=lambda r: -r["mean_f1"]):
        flag = "yes" if r["uses_oracle"] else "-"
        print(f"{r['policy']:<44} {flag:>7} {r['mean_f1']:>8.3f} {r['mean_staleness']:>7.3f}")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
