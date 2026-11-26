"""The only module that calls exCALIBR (``assay_calibration``, MIT, pinned in pyproject.toml).

exCALIBR is a research pipeline rather than a library, so this adapter uses three of its
building blocks directly and converts the result into our ``MixtureFit``:
``BasicScoreset`` (scores + one-hot sample membership), ``Fit.run`` (best of several restarts of
the multi-sample skew-normal EM) and ``thresholds_from_prior`` (Tavtigian LR thresholds).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from regvar.l6_calibration.mixture import MixtureFit

SAMPLE_NAMES = ("Pathogenic/Likely Pathogenic", "Benign/Likely Benign", "gnomAD")


def fit_mixture(
    scores: NDArray[np.float64],
    samples: NDArray[np.int64],
    components: int,
    restarts: int,
    seed: int,
) -> MixtureFit:
    """Fit the mixture. ``samples``: 0 pathogenic, 1 benign, 2 population, per score."""
    from assay_calibration.data_utils.dataset import BasicScoreset
    from assay_calibration.fit_utils.fit import Fit

    scores = np.asarray(scores, dtype=float)
    samples = np.asarray(samples, dtype=np.int64)
    one_hot = np.zeros((len(scores), 3), dtype=bool)
    one_hot[np.arange(len(scores)), samples] = True
    scoreset = BasicScoreset(scores, one_hot, sample_names=list(SAMPLE_NAMES))
    fit = Fit(scoreset)
    models, best, _ = fit.run(
        [components],
        num_fits=restarts,
        bootstrap=False,
        core_limit=1,
        master_seed=seed,
        bootstrap_seed=0,  # exCALIBR derives restart seeds from (master, bootstrap index)
        verbose=False,
    )
    if best is None:
        raise RuntimeError("exCALIBR returned no fit")
    result = models[best]
    params = [tuple(float(v) for v in p) for p in result["component_params"]]
    weights = np.asarray(result["weights"], dtype=float)
    if weights.shape != (3, len(params)):
        raise RuntimeError(f"unexpected exCALIBR weight shape {weights.shape}")
    return MixtureFit(tuple(params), weights)  # type: ignore[arg-type]


def tier_thresholds(
    prior: float, point_values: Sequence[int]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Tavtigian LR+ thresholds (pathogenic, benign) for each point value at ``prior``."""
    from assay_calibration.fit_utils.fit import thresholds_from_prior

    lr_p, lr_b, _ = thresholds_from_prior(
        prior, list(point_values), acmg_mapping_method="tavtigian"
    )
    return np.asarray(lr_p, dtype=float), np.asarray(lr_b, dtype=float)
