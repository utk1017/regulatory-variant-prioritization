"""Statistical power of a test that returned no significant effect."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.special import ndtr, ndtri


def detection_power(
    min_effect: float, se: NDArray[np.float64], alpha: float
) -> NDArray[np.float64]:
    """Power of a two-sided z-test at level ``alpha`` to detect an effect of ``min_effect``.

    A null from a test with a large standard error says little; with a small one it says a lot.
    Missing or non-positive standard errors give NaN (power unknown).
    """
    se = np.asarray(se, dtype=float)
    z = float(ndtri(1 - alpha / 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(se > 0, min_effect / se, np.nan)
    return np.asarray(ndtr(ratio - z) + ndtr(-ratio - z), dtype=float)
