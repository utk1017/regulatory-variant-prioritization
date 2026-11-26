"""Simulation recovery: the models find known truths before they meet real data (slow)."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest
from scipy.stats import skewnorm

from regvar.config import Stage1Config, Stage2Config
from regvar.l4_measurement.measurements import COVARIATES
from regvar.l5_model import stage1, stage2
from regvar.l5_model.options import ModelOptions
from regvar.l6_calibration.excalibr_adapter import fit_mixture

pytestmark = pytest.mark.slow


def _measurements(n: int, seed: int) -> tuple[pl.DataFrame, np.ndarray]:
    """Two lab channels and one AlphaGenome channel of F_expr, each missing for many variants."""
    rng = np.random.default_rng(seed)
    truth = rng.normal(size=n)
    rows = []
    channels = (
        ("mpra_utr", 1.0, 0.2, 0.6, 1),
        ("eqtl", 0.6, 0.3, 0.4, 2),
        ("alphagenome_expression:rna_seq", 0.8, 0.5, 1.0, 4),
    )
    for group, loading, noise, coverage, tier in channels:
        observed = rng.random(n) < coverage
        for i in np.flatnonzero(observed):
            is_ag = group.startswith("alphagenome")
            se = 0.0 if is_ag else noise
            rows.append(
                {
                    "variant_key": f"v{i}",
                    "gene_id": f"G{i % 10}",
                    "group": group,
                    "kind": "alphagenome" if is_ag else "lab",
                    "latent_index": 1,
                    "signed": True,
                    "tier": tier,
                    "relevance_level": 0,
                    "y": float(loading * truth[i] + rng.normal(0, noise)),
                    "se_y": se,
                    "weight": 1.0,
                    "scoring_use": True,
                    "training_only": False,
                    **dict.fromkeys(COVARIATES, 0.0),
                }
            )
    return pl.DataFrame(rows), truth


def test_stage1_recovers_effects_and_loadings_with_missing_channels() -> None:
    measurements, truth = _measurements(400, seed=1)
    config = Stage1Config(steps=3000, learning_rate=0.02, draws=100, restarts=1)
    groups = tuple(sorted(measurements["group"].unique()))
    data = stage1.prepare(measurements, groups, ModelOptions())
    params = stage1.fit_globals(data, config, seed=0).params
    effects = stage1.infer_effects(data, params, config, seed=1)
    index = effects["variant_key"].str.strip_prefix("v").cast(pl.Int64).to_numpy()
    assert np.corrcoef(effects["expression_mean"], truth[index])[0, 1] > 0.85
    loading = dict(zip(groups, params["loading"], strict=True))
    assert loading["mpra_utr"] > loading["eqtl"]  # simulated 1.0 vs 0.6


def test_stage1_recovers_the_activity_expression_correlation_and_method_term() -> None:
    # A fully factorised guide pins the correlation to 0 or +-1 and the method scale to 0 (exact
    # posteriors there); v1 showed rho = 0 / +1 / -1 across folds sharing 80% of their data.
    rng = np.random.default_rng(4)
    n, rho, tau = 1500, 0.6, 0.4
    f = rng.multivariate_normal([0, 0], [[1, rho], [rho, 1]], size=n)
    method = rng.normal(0, tau, size=(n, 2))
    channels = (  # group, latent, loading, noise, coverage, tier
        ("mpra", 0, 1.0, 0.3, 0.3, 1),
        ("eqtl", 1, 0.7, 0.4, 0.3, 2),
        ("alphagenome_activity:dnase", 0, 0.8, 0.4, 1.0, 4),
        ("alphagenome_activity:atac", 0, 0.6, 0.4, 1.0, 4),
        ("alphagenome_expression:rna_seq", 1, 0.8, 0.4, 1.0, 4),
        ("alphagenome_expression:polyadenylation", 1, 0.5, 0.4, 1.0, 4),
    )
    rows = []
    for group, latent, loading, noise, coverage, tier in channels:
        is_ag = group.startswith("alphagenome")
        for i in np.flatnonzero(rng.random(n) < coverage):
            y = loading * f[i, latent] + (method[i, latent] if is_ag else 0.0)
            rows.append(
                {
                    "variant_key": f"v{i}",
                    "gene_id": f"G{i % 10}",
                    "group": group,
                    "kind": "alphagenome" if is_ag else "lab",
                    "latent_index": latent,
                    "signed": True,
                    "tier": tier,
                    "relevance_level": 0,
                    "y": float(y + rng.normal(0, noise)),
                    "se_y": 0.0 if is_ag else noise,
                    "weight": 1.0,
                    "scoring_use": True,
                    "training_only": False,
                    **dict.fromkeys(COVARIATES, 0.0),
                }
            )
    measurements = pl.DataFrame(rows)
    groups = tuple(sorted(measurements["group"].unique()))
    data = stage1.prepare(measurements, groups, ModelOptions())
    config = Stage1Config(
        steps=4000, learning_rate=0.01, final_learning_rate=0.001, draws=50, restarts=1
    )
    for seed in (0, 1):  # single fits, so each start must get there on its own
        params = stage1.fit_globals(data, config, seed=seed).params
        assert params["corr_chol"][1, 0] == pytest.approx(rho, abs=0.15)
        assert params["tau_method"][:2].min() > 0.15  # simulated 0.4; never collapsed to 0
        loading = dict(zip(groups, params["loading"], strict=True))
        assert (
            loading["alphagenome_expression:rna_seq"]
            > loading["alphagenome_expression:polyadenylation"]
        )  # simulated 0.8 vs 0.5; neither switched off


def test_stage2_recovers_the_disease_direction_coefficient() -> None:
    rng = np.random.default_rng(2)
    n = 600
    expression = rng.normal(size=n)
    gene = rng.integers(0, 6, n)
    mechanism = np.where(gene < 3, "loss_of_function", "gain_of_function")
    direction = np.where(gene < 3, -1.0, 1.0)
    eta = -1.0 + 1.5 * direction * expression
    label = rng.random(n) < 1 / (1 + np.exp(-eta))
    genes = pl.DataFrame({"gene_id": [f"G{g}" for g in range(6)], "x": [0.0] * 6})
    table = pl.DataFrame(
        {
            "variant_key": [f"v{i}" for i in range(n)],
            "gene_id": [f"G{g}" for g in gene],
            "region_class": ["promoter"] * n,
            "mechanism": mechanism,
            "phylop": np.zeros(n),
            "activity_mean": np.zeros(n),
            "activity_sd": np.full(n, 0.01),
            "expression_mean": expression,
            "expression_sd": np.full(n, 0.05),
            "splicing_mean": np.zeros(n),
            "splicing_sd": np.full(n, 0.01),
        }
    )
    data = stage2.prepare(table, genes, stage2.ConservationScale(0.0, 1.0))
    config = Stage2Config(inference="nuts", warmup=300, samples=300)
    samples = stage2.fit(data, label, config, ModelOptions(), seed=0)
    beta_expr = samples["beta"][:, 1]
    # With weak priors the posterior should agree with maximum likelihood on the same sample
    # (this sample's MLE is ~1.2, not the generating 1.5: that is sampling noise, not bias).
    from sklearn.linear_model import LogisticRegression

    design = np.column_stack([direction * expression, np.eye(6)[gene]])
    mle = LogisticRegression(C=np.inf, fit_intercept=False, max_iter=5000).fit(design, label)
    assert beta_expr.mean() == pytest.approx(mle.coef_[0, 0], abs=0.15)
    assert np.quantile(beta_expr, 0.025) > 0.8  # clearly positive: the disease direction


def test_excalibr_recovers_the_population_prior() -> None:
    rng = np.random.default_rng(0)
    pathogenic = skewnorm.rvs(2, loc=1.5, scale=1.0, size=300, random_state=rng)
    benign = skewnorm.rvs(-2, loc=-1.0, scale=1.0, size=600, random_state=rng)
    is_p = rng.random(2000) < 0.15
    population = np.where(
        is_p,
        skewnorm.rvs(2, loc=1.5, scale=1.0, size=2000, random_state=rng),
        skewnorm.rvs(-2, loc=-1.0, scale=1.0, size=2000, random_state=rng),
    )
    scores = np.concatenate([pathogenic, benign, population])
    samples = np.concatenate([np.zeros(300), np.ones(600), np.full(2000, 2)]).astype(np.int64)
    fit = fit_mixture(scores, samples, components=2, restarts=4, seed=1)
    assert fit.prior(population) == pytest.approx(0.15, abs=0.03)
