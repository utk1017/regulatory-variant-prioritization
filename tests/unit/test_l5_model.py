from __future__ import annotations

from pathlib import Path

import jax.numpy as jnp
import numpy as np
import polars as pl
import pytest

from regvar.config import PointsConfig, Stage1Config
from regvar.l4_measurement.measurements import COVARIATES
from regvar.l5_model import stage1, stage2
from regvar.l5_model.options import ModelOptions
from regvar.l5_model.pipeline import ModelArtifacts, rescore, run_model
from regvar.l5_model.points import points_baseline
from tests import synthetic


def test_gene_folds_are_deterministic_and_use_every_fold() -> None:
    genes = [f"G{i}" for i in range(10)]
    folds = stage1.gene_folds(genes, 3, seed=1)
    assert folds == stage1.gene_folds(list(reversed(genes)), 3, seed=1)
    assert set(folds.values()) == {0, 1, 2}


def test_ablation_names_map_to_options() -> None:
    assert ModelOptions.ablation("no_direction").no_direction
    with pytest.raises(ValueError, match="unknown"):
        ModelOptions.ablation("fixed_prior")


def test_points_follow_the_svi_style_rules() -> None:
    measurements, variants = synthetic.panel(n_per_gene=6)
    points = points_baseline(variants, measurements, PointsConfig())
    lof = variants.filter(pl.col("gene_id") == "G_LOF1").select("variant_key", "gene_id", "phylop")
    joined = points.join(lof, on=["variant_key", "gene_id"])
    lab = measurements.filter(pl.col("kind") == "lab").join(lof, on=["variant_key", "gene_id"])
    for key, effect in lab.select("variant_key", "effect").rows():
        row = joined.filter(pl.col("variant_key") == key).row(0, named=True)
        # loss of function: a measured decrease is the disease direction (+2), an increase is not
        assert row["points_functional"] == (2 if effect < 0 else 0)
    assert (
        points["points_total"]
        == points.select(pl.col("^points_[a-z]+$").exclude("points_total")).sum_horizontal()
    ).all()


def test_direction_flips_with_the_mechanism() -> None:
    params = {
        "mu": jnp.array(0.0),
        "gamma": jnp.zeros(1),
        "tau_gene": jnp.array(0.0),
        "gene_eps": jnp.zeros(2),
        "beta": jnp.array([0.0, 1.0, 0.0, 0.0]),
        "tau_region": jnp.array(0.0),
        "region_eps": jnp.zeros(len(stage2.REGIONS)),
    }
    effects = jnp.array([[0.0, -1.0, 0.0], [0.0, -1.0, 0.0], [0.0, -1.0, 0.0]])
    d = {
        "gene": jnp.array([0, 1, 0]),
        "region": jnp.array([0, 0, 0]),
        "direction": jnp.array([-1.0, 1.0, 0.0]),  # LoF, GoF, unknown
        "conservation": jnp.zeros(3),
    }
    eta = np.asarray(stage2.linear_predictor(params, effects, d, jnp.zeros((2, 1)), ModelOptions()))
    assert eta.tolist() == [
        1.0,
        -1.0,
        1.0,
    ]  # a decrease counts for LoF, against GoF, |.| if unknown
    flat = stage2.linear_predictor(
        params, effects, d, jnp.zeros((2, 1)), ModelOptions(no_direction=True)
    )
    assert np.asarray(flat).tolist() == [1.0, 1.0, 1.0]


@pytest.fixture(scope="module")
def fitted() -> tuple[pl.DataFrame, pl.DataFrame, object]:
    measurements, variants = synthetic.panel()
    outputs = run_model(
        measurements, variants, synthetic.fast_model_config(), ModelOptions(), seed=3
    )
    return measurements, variants, outputs


def test_run_model_scores_every_variant_out_of_gene(fitted: tuple) -> None:
    measurements, variants, outputs = fitted
    predictions = outputs.predictions
    assert predictions.height == variants.height
    assert set(predictions["fit"]) == {f"logo:{g}" for g in synthetic.GENES}
    assert outputs.draws.shape == (variants.height, synthetic.fast_model_config().stage2.draws)
    assert predictions["p_mean"].is_between(0, 1).all()
    assert (predictions["p_lo"] <= predictions["p_hi"]).all()
    assert set(outputs.artifacts.fits) == {"full", *synthetic.GENES}
    # stage 1 recovers the simulated expression effects from the measurements
    truth = measurements.filter(pl.col("kind") == "lab").select("variant_key", "effect")
    joined = outputs.effects.join(truth, on="variant_key")
    assert np.corrcoef(joined["expression_mean"], joined["effect"])[0, 1] > 0.7
    assert (outputs.effects["n_lab_expression"] > 0).sum() == truth.height


def test_artifacts_round_trip_and_rescore(fitted: tuple, tmp_path: Path) -> None:
    measurements, variants, outputs = fitted
    outputs.artifacts.save(tmp_path)
    loaded = ModelArtifacts.load(tmp_path)
    assert loaded.folds == outputs.artifacts.folds
    assert set(loaded.fits) == set(outputs.artifacts.fits)
    np.testing.assert_allclose(loaded.fits["full"]["beta"], outputs.artifacts.fits["full"]["beta"])
    np.testing.assert_allclose(
        loaded.genes.drop("gene_id").to_numpy(), outputs.artifacts.genes.drop("gene_id").to_numpy()
    )
    # a subset spanning several genes but not all (a single gene would broadcast silently)
    some_genes = sorted(variants["gene_id"].unique())[:2]
    subset = pl.concat([variants.filter(pl.col("gene_id") == g).head(4) for g in some_genes])
    assert subset["gene_id"].n_unique() == 2
    preds, draws = rescore(
        measurements.filter(pl.col("scoring_use")), subset, loaded, synthetic.fast_model_config(), 0
    )
    assert sorted(preds["variant_key"]) == sorted(subset["variant_key"])
    assert draws.shape[0] == subset.height


def test_diverged_stage1_fit_is_reported() -> None:
    import pytest

    from regvar.l5_model.stage1 import check_finite

    check_finite({"loading": np.ones(3)}, np.array([3.0, 2.0]))
    with pytest.raises(FloatingPointError, match="loading"):
        check_finite({"loading": np.array([1.0, np.nan])}, np.array([3.0, np.nan]))


def test_noise_stays_finite_for_extreme_covariates() -> None:
    # covariates . gamma (~6,000) would overflow exp() without the clamp (inf noise, NaN gradients)
    import jax
    import jax.numpy as jnp
    from numpyro.handlers import condition, seed, trace

    from regvar.l5_model import stage1

    model = stage1.make_model(n_variants=1, n_groups=1, ordered_tiers=True)
    d = {
        "variant": jnp.array([0]),
        "latent": jnp.array([0]),
        "signed": jnp.array([True]),
        "group": jnp.array([0]),
        "tier": jnp.array([3]),
        "is_ag": jnp.array([1.0]),
        "relevance": jnp.array([0]),
        "y": jnp.array([1.0]),
        "se": jnp.array([0.0]),
        "weight": jnp.array([1.0]),
        "covariates": jnp.full((1, len(COVARIATES)), 50.0),
    }
    fixed = {
        "gamma": jnp.full(len(COVARIATES), 10.0),
        "z": jnp.zeros((1, 2)),
        "u": jnp.zeros((1, 3)),
    }
    conditioned = condition(model, data=fixed)
    records = trace(seed(conditioned, 0)).get_trace(d)["records"]["fn"].log_factor
    assert np.isfinite(float(records))

    def gamma_loss(gamma: jax.Array) -> jax.Array:
        site = trace(seed(condition(model, data=fixed | {"gamma": gamma}), 0)).get_trace(d)
        return site["records"]["fn"].log_factor

    assert np.all(np.isfinite(np.asarray(jax.grad(gamma_loss)(fixed["gamma"]))))


def test_fit_globals_keeps_the_restart_with_the_lowest_loss(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    finals = {0: 5.0, 1009: 2.0, 2018: 9.0}  # seed offsets of restarts 0, 1, 2

    def fake_fit(
        data: object, config: object, seed: int
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        return {"seed": np.array(seed)}, np.full(20, finals[seed])

    monkeypatch.setattr(stage1, "_fit_once", fake_fit)
    fit = stage1.fit_globals(None, Stage1Config(restarts=3), seed=0)  # type: ignore[arg-type]
    assert int(fit.params["seed"]) == 1009
    assert fit.restart_losses == (5.0, 2.0, 9.0)


# --- regression calibration of coded lab groups (v1.1, lab_calibration.py) -------------------


def _ruler() -> pl.DataFrame:
    from regvar.l5_model import lab_calibration

    return pl.DataFrame(
        {
            "variant_key": ["a1", "a2", "b1", "c1", "c2"],
            "gene_id": ["A", "A", "B", "C", "C"],
            "group": ["coded"] * 5,
            "code": [1.0, 1.0, 1.0, 1.0, 0.0],
            "latent": ["splicing"] * 5,
            "mean": [9.0, 9.0, 2.0, 4.0, 0.5],
            "sd": [0.1, 0.1, 0.3, 0.4, 0.2],
        },
        schema=lab_calibration.RULER_SCHEMA,
    )


def test_leave_gene_out_never_uses_the_variants_own_gene() -> None:
    from regvar.l5_model import lab_calibration

    codes = pl.DataFrame(
        {
            "variant_key": ["a1", "x"],
            "gene_id": ["A", "D"],
            "group": ["coded", "coded"],
            "code": [1.0, 0.0],
            "latent": ["splicing", "splicing"],
        }
    )
    out = {r["variant_key"]: r for r in lab_calibration.leave_gene_out(codes, _ruler()).to_dicts()}
    # a1 (gene A): code-1 rows of genes B and C only, never A's own 9.0s
    assert out["a1"]["cal_mean"] == pytest.approx(3.0)
    assert out["a1"]["n_ruler"] == 2
    # mixture variance: mean within-variant variance + variance of the means
    assert out["a1"]["cal_sd"] == pytest.approx(np.sqrt((0.09 + 0.16) / 2 + 1.0))
    assert out["x"]["cal_mean"] == pytest.approx(0.5) and out["x"]["n_ruler"] == 1


def test_calibration_replaces_an_effect_only_where_codes_are_its_only_evidence() -> None:
    from regvar.l5_model import lab_calibration

    effects = pl.DataFrame(
        {
            "variant_key": ["only", "both"],
            "gene_id": ["D", "D"],
            "splicing_mean": [1.5, 2.6],
            "splicing_sd": [0.6, 0.1],
            "activity_mean": [0.2, 0.3],
        }
    )
    base = {"training_only": False, "latent": "splicing"}
    records = pl.DataFrame(
        [
            {"variant_key": "only", "gene_id": "D", "group": "coded", "effect": 1.0, **base},
            {"variant_key": "both", "gene_id": "D", "group": "coded", "effect": 1.0, **base},
            {"variant_key": "both", "gene_id": "D", "group": "ag:splice", "effect": 0.3, **base},
            {"variant_key": "only", "gene_id": "D", "group": "mpra", "effect": 0.1}
            | {"training_only": False, "latent": "activity"},
        ]
    )
    out = lab_calibration.calibrate(effects, records, ("coded",), _ruler())
    by = {r["variant_key"]: r for r in out.to_dicts()}
    assert by["only"]["splicing_mean"] == pytest.approx(6.0)  # mean of 9, 9, 2, 4 (gene D)
    assert by["only"]["calibrated_latents"] == "splicing"
    assert by["only"]["activity_mean"] == 0.2  # other effects untouched
    assert by["both"]["splicing_mean"] == 2.6 and by["both"]["calibrated_latents"] is None


def test_calibration_refuses_a_continuous_group() -> None:
    from regvar.l5_model import lab_calibration

    records = pl.DataFrame(
        {
            "variant_key": [f"v{i}" for i in range(30)],
            "gene_id": ["G"] * 30,
            "group": ["mpra"] * 30,
            "effect": np.linspace(-1, 1, 30),
            "latent": ["activity"] * 30,
            "training_only": [False] * 30,
        }
    )
    with pytest.raises(ValueError, match="coded assay"):
        lab_calibration.coded(records, ("mpra",))


def _with_coded_group(measurements: pl.DataFrame) -> tuple[pl.DataFrame, set[str]]:
    """Give every third variant a coded expression result as its only scored expression
    evidence (its AlphaGenome record leaves the score); the code rises with the effect."""
    ag = measurements.filter(pl.col("kind") == "alphagenome")
    targets = ag.filter(pl.int_range(pl.len()) % 3 == 0)
    code = (
        pl.when(pl.col("effect") > 0.4)
        .then(1.0)
        .when(pl.col("effect") > -0.4)
        .then(0.5)
        .otherwise(0.0)
    )
    coded = targets.with_columns(
        modality=pl.lit("splicing_assay"),
        group=pl.lit("coded"),
        channel=pl.lit("coded"),
        kind=pl.lit("lab"),
        tier=pl.lit(1, dtype=pl.Int64),
        signed=pl.lit(True),
        effect=code,
        y=code,
        se=pl.lit(0.25),
        se_y=pl.lit(0.25),
        scoring_use=pl.lit(True),
    )
    keys = set(targets["variant_key"])
    others = measurements.with_columns(
        scoring_use=pl.when(pl.col("variant_key").is_in(keys))
        .then(pl.col("kind") != "alphagenome")
        .otherwise(pl.col("scoring_use"))
    )
    # those variants keep only the coded result in their score
    others = others.filter(~(pl.col("variant_key").is_in(keys) & (pl.col("kind") == "lab")))
    return pl.concat([others, coded.select(others.columns)], how="vertical_relaxed"), keys


def test_run_model_calibrates_coded_groups_and_rescore_reuses_the_ruler(tmp_path: Path) -> None:
    from dataclasses import replace

    from regvar.config import ModelConfig

    measurements, variants = synthetic.panel()
    measurements, coded_keys = _with_coded_group(measurements)
    fast = synthetic.fast_model_config()
    config = ModelConfig(
        stage1=fast.stage1.model_copy(update={"calibrated_lab_groups": ("coded",)}),
        stage2=fast.stage2,
    )
    outputs = run_model(measurements, variants, config, ModelOptions(), seed=5)
    artifacts = outputs.artifacts
    assert artifacts.calibrated_groups == ("coded",)
    assert set(artifacts.ruler["variant_key"]) == coded_keys  # every coded variant has AG

    calibrated = outputs.effects.filter(pl.col("calibrated_latents") == "expression")
    assert set(calibrated["variant_key"]) == coded_keys
    # each calibrated effect is the same-code mean over the other genes' ruler rows
    row = calibrated.row(0, named=True)
    code_of = dict(
        measurements.filter(pl.col("group") == "coded").select("variant_key", "effect").rows()
    )
    ruler = artifacts.ruler
    expected = ruler.filter(
        (pl.col("code") == code_of[row["variant_key"]]) & (pl.col("gene_id") != row["gene_id"])
    )["mean"].mean()
    assert row["expression_mean"] == pytest.approx(expected)
    # codes rise with the effect, so the ruler means should too
    by_code = ruler.group_by("code").agg(pl.col("mean").mean()).sort("code")["mean"].to_list()
    assert by_code == sorted(by_code)

    artifacts.save(tmp_path)
    loaded = ModelArtifacts.load(tmp_path)
    assert loaded.calibrated_groups == ("coded",)
    assert loaded.ruler.equals(artifacts.ruler)
    subset = variants.filter(pl.col("variant_key").is_in(sorted(coded_keys)[:6]))
    scoring = measurements.filter(pl.col("scoring_use"))
    with_ruler, _ = rescore(scoring, subset, loaded, config, 0)
    without, _ = rescore(scoring, subset, replace(loaded, calibrated_groups=()), config, 0)
    assert not np.allclose(with_ruler["p_mean"], without["p_mean"])
