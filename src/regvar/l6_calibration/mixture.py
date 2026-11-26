"""A fitted multi-sample skew-normal mixture: densities, likelihood ratios and the prior.

The fit itself comes from exCALIBR (``excalibr_adapter``); evaluating it is plain scipy, so
saved fits can be reused (bootstraps, the masking experiment) without refitting.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import skewnorm

PATHOGENIC, BENIGN, POPULATION = 0, 1, 2
Floats = NDArray[np.float64]


@dataclass(frozen=True)
class MixtureFit:
    components: tuple[tuple[float, float, float], ...]  # (skewness, loc, scale) per component
    weights: Floats  # (3 samples, K components): pathogenic, benign, population

    def densities(self, x: Floats, sample: int) -> Floats:
        """Weighted component densities, shape (K, n)."""
        x = np.asarray(x, dtype=float)
        return np.array(
            [
                w * skewnorm.pdf(x, a, loc, scale)
                for (a, loc, scale), w in zip(self.components, self.weights[sample], strict=True)
            ]
        )

    def log_lr(self, x: Floats) -> Floats:
        """log f_pathogenic(x) - log f_benign(x) (log positive likelihood ratio)."""
        with np.errstate(divide="ignore"):
            return np.log(self.densities(x, PATHOGENIC).sum(0)) - np.log(
                self.densities(x, BENIGN).sum(0)
            )

    def prior(
        self, population_scores: Floats, tolerance: float = 1e-6, steps: int = 10_000
    ) -> float:
        """Proportion of pathogenic variants in the population sample (EM, as in exCALIBR)."""
        f_p = self.densities(population_scores, PATHOGENIC).sum(0)
        f_b = self.densities(population_scores, BENIGN).sum(0)
        prior = 0.5
        for _ in range(steps):
            with np.errstate(divide="ignore", invalid="ignore"):
                posterior = 1.0 / (1.0 + (1.0 - prior) / prior * f_b / f_p)
            updated = float(np.nanmean(posterior))
            if abs(updated - prior) < tolerance:
                return min(max(updated, 1e-6), 1 - 1e-6)
            prior = min(max(updated, 1e-6), 1 - 1e-6)
        return prior

    def to_dict(self) -> dict[str, Any]:
        return {"components": [list(c) for c in self.components], "weights": self.weights.tolist()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MixtureFit:
        return cls(
            tuple((float(a), float(loc), float(scale)) for a, loc, scale in data["components"]),
            np.asarray(data["weights"], dtype=float),
        )


def posterior(log_lr: Floats, prior: float) -> Floats:
    """P(pathogenic | score) from the likelihood ratio and the prior."""
    odds = np.exp(np.clip(log_lr, -50, 50)) * prior / (1 - prior)
    return np.asarray(odds / (1 + odds), dtype=float)


def points_from_lr(
    log_lr: Floats,
    lr_pathogenic: ArrayLike,
    lr_benign: ArrayLike,
    point_values: Sequence[int],
) -> NDArray[np.int64]:
    """ACMG points: the largest point value whose LR threshold is reached (negative = benign).

    ``lr_pathogenic[i]`` / ``lr_benign[i]`` are the LR+ thresholds for ``point_values[i]``.
    """
    log_lr = np.asarray(log_lr, dtype=float)
    points = np.zeros(log_lr.shape, dtype=np.int64)
    pairs = zip(point_values, np.asarray(lr_pathogenic), np.asarray(lr_benign), strict=True)
    for value, lr_p, lr_b in sorted(pairs):
        points = np.where(log_lr >= np.log(lr_p), value, points)
        points = np.where(log_lr <= np.log(lr_b), -value, points)
    return points


STRENGTHS = {1: "supporting", 2: "moderate", 3: "moderate", 4: "strong", 8: "very_strong"}


def strength(points: int | None) -> str:
    """ClinGen strength label for a point value (5-7 count as strong)."""
    if points is None:
        return "not_evaluable"
    if points == 0:
        return "indeterminate"
    size = abs(points)
    level = STRENGTHS.get(size, "strong" if 4 <= size < 8 else "very_strong")
    return f"{'pathogenic' if points > 0 else 'benign'}_{level}"
