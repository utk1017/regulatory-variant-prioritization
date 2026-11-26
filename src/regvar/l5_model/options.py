"""Switches that turn model parts off (for the evaluation ablations), and a JAX memory helper."""

from __future__ import annotations

import gc
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class ModelOptions:
    no_alphagenome: bool = False  # stage 1 without AlphaGenome records (conservation kept)
    no_conservation: bool = False  # stage 2 without phyloP
    no_direction: bool = False  # stage 2 uses effect magnitude, not the disease direction
    no_power_weighting: bool = False  # tested-nulls count fully whatever their power
    no_relevance_weighting: bool = False  # every context counts as primary

    @classmethod
    def ablation(cls, name: str) -> ModelOptions:
        """Options for a named model ablation (``fixed_prior`` is a Layer 6 ablation)."""
        names = {f.name for f in fields(cls)}
        if name not in names:
            raise ValueError(f"unknown model ablation {name!r}; choose from {sorted(names)}")
        return cls(**{name: True})


def release_compiled() -> None:
    """Free JAX's compiled programs after a fit.

    Every fit (cross-fitting fold, leave-one-gene-out refit) has new array shapes, so no compiled
    program is reused, and compiled SVI loops hold their data as constants: without this, memory
    grows with every fit (~400 MB per stage-1 fold on the v1 data) until the run is killed.
    """
    import jax

    jax.clear_caches()  # type: ignore[no-untyped-call]
    gc.collect()
