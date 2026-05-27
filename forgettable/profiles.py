"""Preset decay profiles for common agent use cases."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Union


@dataclass(frozen=True)
class Profile:
    """
    Decay configuration for a FadeMem instance.

    lml_beta       : decay exponent for long-term layer  (< 1 → slow sub-linear fade)
    sml_beta       : decay exponent for short-term layer (> 1 → fast super-linear fade)
    stability_scale: converts importance [0,1] to days.
                     R(t) = exp(-(t / (S × scale))^β)
                     At S=1 and β≈0.8, half-life ≈ scale × 0.7 days.
                     Tune this to control how long "important" memories survive.
    """

    name: str
    lml_beta: float
    sml_beta: float
    stability_scale: float        # days — scales importance into time domain
    lml_eviction: float           # retention below this → evict from LML
    sml_eviction: float           # retention below this → evict from SML
    promote_threshold: float      # importance above this → SML promotes to LML
    demote_threshold: float       # importance below this → LML demotes to SML
    # importance() weights (must sum to ~1.0)
    imp_alpha: float              # relevance weight
    imp_beta: float               # frequency weight
    imp_gamma: float              # recency weight


# ---------------------------------------------------------------------------
# Built-in profiles
# ---------------------------------------------------------------------------

ASSISTANT = Profile(
    name="assistant",
    lml_beta=0.8,
    sml_beta=1.2,
    stability_scale=14,           # max-importance memory half-life ~10 days
    lml_eviction=0.05,
    sml_eviction=0.10,
    promote_threshold=0.70,
    demote_threshold=0.30,
    imp_alpha=0.4,
    imp_beta=0.3,
    imp_gamma=0.3,
)
"""
General-purpose conversational assistant.
Balanced importance weighting; frequently-accessed memories survive ~2 weeks.
"""

RESEARCHER = Profile(
    name="researcher",
    lml_beta=0.6,
    sml_beta=0.9,
    stability_scale=35,           # max-importance memory half-life ~25 days
    lml_eviction=0.02,
    sml_eviction=0.12,
    promote_threshold=0.55,
    demote_threshold=0.20,
    imp_alpha=0.45,
    imp_beta=0.50,               # frequency-heavy: often-cited facts persist
    imp_gamma=0.05,              # recency very low: old-but-referenced facts survive
)
"""
Long-running research agents that accumulate domain knowledge over weeks.
Frequency-heavy importance: facts that are retrieved repeatedly stay alive
regardless of age. One-off tangential observations decay out within ~2 weeks.
Half-life at max importance: ~25 days.
"""

TASK = Profile(
    name="task",
    lml_beta=1.0,
    sml_beta=1.5,
    stability_scale=5,            # max-importance memory half-life ~3.5 days
    lml_eviction=0.15,
    sml_eviction=0.25,
    promote_threshold=0.80,
    demote_threshold=0.40,
    imp_alpha=0.3,
    imp_beta=0.2,
    imp_gamma=0.5,               # recency-heavy: latest context wins
)
"""
Short-horizon task agents (code generation, data pipelines).
Aggressive decay — context is ephemeral and stales within days.
Recency-heavy importance: freshest observations dominate retrieval.
"""


_REGISTRY: dict[str, Profile] = {
    "assistant": ASSISTANT,
    "researcher": RESEARCHER,
    "task": TASK,
}


def resolve_profile(p: Union[str, Profile]) -> Profile:
    if isinstance(p, Profile):
        return p
    key = p.lower().strip()
    if key not in _REGISTRY:
        valid = ", ".join(f'"{k}"' for k in _REGISTRY)
        raise ValueError(f"Unknown profile {p!r}. Valid options: {valid}")
    return _REGISTRY[key]
