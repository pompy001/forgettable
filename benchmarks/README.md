# Tier A — Decay-Isolation Benchmark

Grades one thing: **at day D, is the right set of facts still live?**

Retrieval never enters the loop. Each library is driven purely as a retention policy, so a
zero-dependency store and an embeddings-plus-graph store are compared on the same axis
instead of on the quality of their retrievers.

This file is the **pre-registration**. Metrics were fixed here before any library other than
`forgettable` was added. No metric may be introduced after seeing another library's results.

---

## Why this tier exists

Running "recall@5 on LoCoMo" across these libraries measures *retrieval stacks*, not
*forgetting policies*. A library with sentence-transformers and an entity graph beats one with
word overlap for reasons that have nothing to do with decay. Tier A removes that confound;
Tier B measures the whole stack and says so on every chart.

## Corpus

`corpus.py` holds a fixed, hand-written month with an engineering assistant — 24 facts, no
randomness and no seed, so there is nothing to accuse us of having tuned. Every fact is
readable and its ground truth checkable by eye.

| Kind | Count | Ground truth | What it tests |
|---|---|---|---|
| `durable` | 9 | live forever after observation | does the policy keep standing facts |
| `reinforced` | 3 | live forever; accessed repeatedly | does frequency of use protect a memory |
| `transient` | 8 | live only for `ttl_days` | does the policy clear finished context |
| `superseded` | 4 | live only until the replacement arrives | does a contradicted fact get dropped |

Checkpoints: **day 1, 7, 14, 30, 90.**

## Metrics

Scored at each checkpoint against the corpus's declared ground truth:

| Metric | Definition |
|---|---|
| `keep_precision` | of what survived, the fraction that should have |
| `keep_recall` | of what should have survived, the fraction that did |
| `keep_f1` | harmonic mean of the two — **the headline number** |
| `staleness_rate` | superseded facts still live / all superseded facts so far |
| `live_count`, `live_bytes` | retained volume, the cost side of the trade |

`keep_precision` is **1.0 by convention on an empty live set** — nothing was wrongly kept.
That is vacuous, so it is never read alone; `keep_f1` is 0 for a policy that forgets
everything. The runner's tests assert exactly this using two degenerate reference policies,
a hoarder and an amnesiac. If the harness cannot separate those two, it measures nothing.

## Oracle variants

A run marked `uses_oracle: true` was allowed to read the corpus's ground-truth `kind` label —
in practice, pinning every fact labelled `durable`.

**These are ceilings, not scores.** Pinning by kind presumes you already know which facts are
permanent, which is the hard part of the problem. Report them as an upper bound and never
against another library's unassisted run.

## Running it

```bash
python3 -m benchmarks.run_tier_a --out results/tier_a.json
python3 -m pytest tests/test_benchmark_metrics.py tests/test_benchmark_corpus.py tests/test_benchmark_runner.py
```

Time is simulated via `Memory.freeze_time()` from a fixed epoch, so runs are deterministic and
take milliseconds. No API keys, no network, no LLM calls.

## Adding a library

Implement `PolicyAdapter` in `adapters.py` — `observe`, `access`, `advance_to`, `live_ids`,
`live_bytes`. Do **not** read the `kind` argument unless the adapter sets `uses_oracle = True`;
it is the ground-truth label, and a policy that keeps everything marked `durable` scores
perfectly while implementing no retention logic at all.

Each library must be given its best documented configuration, not its default. Pin exact
versions in the results file.

## Status

| Library | Tier A | Note |
|---|---|---|
| forgettable | ✅ v0.2.0 | 3 profiles + 2 oracle ceilings |
| memory-decay-engine | ✅ `ebdef65` | MIT; both engines run (ebbinghaus + recency baseline) |
| YourMemory | ⬜ | CC-BY-NC-4.0 — confirm terms permit publication first |
| memagent | ⬜ | unverified; verify or drop |

Third-party sources are fetched by `fetch_vendor.sh` at pinned revisions into `vendor/`,
which is gitignored — we run them, we do not redistribute them.

## Results, 2026-09-06

Unassisted policies, mean over the five checkpoints. Oracle rows are ceilings and are
listed separately because they are not comparable to unassisted runs.

| Policy | mean F1 | mean staleness |
|---|---|---|
| forgettable[researcher] | 0.766 | 0.250 |
| memory-decay-engine[ebbinghaus] | 0.723 | 0.000 |
| memory-decay-engine[recency baseline] | 0.660 | 0.200 |
| forgettable[assistant] | 0.639 | 0.000 |
| forgettable[task] | 0.419 | 0.000 |
| *forgettable[assistant]+pinned-oracle* | *0.919* | *0.000* |
| *forgettable[researcher]+pinned-oracle* | *0.874* | *0.400* |

Read honestly:

- **forgettable's default profile loses to both.** `assistant` (0.639) is beaten by
  memory-decay-engine (0.723) and by its own naive recency baseline (0.660).
- **`researcher` leads only by hoarding.** It tops the table at 0.766, but carries 0.250
  staleness — at day 14 it is holding *every* superseded fact (staleness 1.00) and 19 live
  items against memory-decay-engine's 13. Higher F1 bought with contradicted facts is not
  obviously the better policy.
- **Non-linear reinforcement works.** memory-decay-engine multiplies stability on every
  recall (`S *= 1 + ln(1 + recalls)`), and at day 90 still holds 3 reinforced facts where
  forgettable[assistant] holds none.
- **Everything unpinned collapses at day 90.** No unassisted policy exceeds 0.25 recall
  there. Standing facts that are simply never re-accessed are lost by every decay rule
  tested — the decay-on-time-not-utility gap, measured.

### Threats to validity

- One corpus, one shape. memory-decay-engine's README notes its defaults were swept for a
  particular session rhythm; this corpus is not that rhythm.
- memory-decay-engine counts turns, not days. `turns_per_day=1.0` is a declared modelling
  choice and appears in every policy name; a different mapping moves its numbers.
- 24 facts is small. Treat gaps under ~0.05 F1 as noise.
