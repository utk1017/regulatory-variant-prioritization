"""Command-line entry point: `regvar <step>`. Snakemake calls one command per rule."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated

import typer

from regvar.config import RunConfig, load_run_config, load_sources
from regvar.paths import DataLayout

app = typer.Typer(no_args_is_help=True, add_completion=False, help=__doc__)

DEFAULT_RUN_CONFIG = Path("configs/run_v1.yaml")
DEFAULT_SOURCES = Path("configs/sources.yaml")
DEFAULT_LOCK = Path("configs/sources.lock.json")

ConfigOption = Annotated[Path, typer.Option("--config", help="Run config YAML.")]
SourcesOption = Annotated[Path, typer.Option("--sources", help="Data source registry YAML.")]


def _own_data(config: Path, step: str) -> RunConfig:
    """Load a run config for a step that makes data (Layers 0-3, region queries).

    A run with ``upstream_run`` reuses that run's data, so it must not make its own.
    """
    run = load_run_config(config)
    if run.upstream_run:
        raise typer.BadParameter(
            f"run {run.run_id} reuses Layers 0-3 from run {run.upstream_run}: run {step} with "
            f"that run's config"
        )
    return run


@app.command()
def sources(path: SourcesOption = DEFAULT_SOURCES) -> None:
    """List the registered external data sources and how many of their files are pinned."""
    from regvar.sources.fetch import read_lock

    pinned = read_lock(DEFAULT_LOCK)
    for source in load_sources(path).sources:
        n_pinned = sum(f.lock_key(source.name) in pinned for f in source.files)
        files = f"{n_pinned}/{len(source.files)} pinned" if source.files else "-"
        typer.echo(
            f"{source.name:<20} {source.version:<16} {source.access.value:<14} {files:<11} "
            f"{source.licence}"
        )


@app.command("check-config")
def check_config(
    config: ConfigOption = DEFAULT_RUN_CONFIG, sources_path: SourcesOption = DEFAULT_SOURCES
) -> None:
    """Validate the run config and the source registry."""
    run = load_run_config(config)
    registry = load_sources(sources_path)
    typer.echo(f"run {run.run_id}: OK ({run.genome_build}, ClinVar {run.clinvar.release})")
    typer.echo(f"sources: {len(registry.sources)} registered")


@app.command()
def fetch(
    source: str,
    config: ConfigOption = DEFAULT_RUN_CONFIG,
    sources_path: SourcesOption = DEFAULT_SOURCES,
    refresh: Annotated[
        bool, typer.Option(help="Accept changed upstream content and re-pin it.")
    ] = False,
) -> None:
    """Download one registered source into data/raw and pin its content."""
    from regvar.sources.fetch import fetch_source

    run = load_run_config(config)
    record = fetch_source(
        load_sources(sources_path).get(source),
        DataLayout(run.data_dir),
        DEFAULT_LOCK,
        refresh=refresh,
    )
    for name, item in record.files.items():
        typer.echo(f"{source}/{name}: {item.bytes:,} bytes, sha256 {item.sha256[:12]}")


@app.command("fetch-regions")
def fetch_regions(
    source: str,
    config: ConfigOption = DEFAULT_RUN_CONFIG,
    sources_path: SourcesOption = DEFAULT_SOURCES,
) -> None:
    """Query a remote source for the panel regions only (network step)."""
    from regvar.regional import fetch_regional

    out = fetch_regional(source, _own_data(config, "fetch-regions"), config, sources_path)
    typer.echo(f"wrote {out}")


@app.command()
def l0(
    step: Annotated[str, typer.Argument(help="candidates | panel | variants")],
    config: ConfigOption = DEFAULT_RUN_CONFIG,
) -> None:
    """Layer 0: panel candidates, panel, variant sets, region classes, gene context."""
    from regvar.l0_intake import run

    steps = {
        "candidates": run.write_candidates,
        "panel": run.write_panel,
        "variants": run.write_variants,
    }
    if step not in steps:
        raise typer.BadParameter(f"unknown step {step!r}; choose from {sorted(steps)}")
    outputs = steps[step](_own_data(config, "l0"), config)
    for path in outputs if isinstance(outputs, tuple) else (outputs,):
        typer.echo(f"wrote {path}")


@app.command()
def l1(
    config: ConfigOption = DEFAULT_RUN_CONFIG, sources_path: SourcesOption = DEFAULT_SOURCES
) -> None:
    """Layer 1: build EvidenceRecords from all sources."""
    from regvar.l1_evidence.run import write_evidence

    typer.echo(f"wrote {write_evidence(_own_data(config, 'l1'), config, sources_path)}")


@app.command()
def l2(config: ConfigOption = DEFAULT_RUN_CONFIG) -> None:
    """Layer 2: relevance, availability, evidence strata, AlphaGenome requests."""
    from regvar.l2_gaps.run import write_gaps

    for path in write_gaps(_own_data(config, "l2"), config):
        typer.echo(f"wrote {path}")


@app.command()
def l3(
    step: Annotated[str, typer.Argument(help="plan | score | records | all")] = "all",
    config: ConfigOption = DEFAULT_RUN_CONFIG,
    limit: Annotated[int | None, typer.Option(help="Score at most this many calls.")] = None,
    workers: Annotated[
        int | None, typer.Option(help="Concurrent calls (overrides config).")
    ] = None,
) -> None:
    """Layer 3: AlphaGenome 2 predictions (plan -> score [network, resumable] -> records)."""
    from regvar.l3_alphagenome import run

    if step not in {"plan", "score", "records", "all"}:
        raise typer.BadParameter(f"unknown step {step!r}; choose plan, score, records or all")
    run_config = _own_data(config, "l3")
    if step in {"plan", "all"}:
        for path in run.write_plan(run_config, config):
            typer.echo(f"wrote {path}")
    if step in {"score", "all"}:
        summary = run.score(run_config, limit=limit, workers=workers)
        typer.echo(
            f"scored {summary.ok} ok, {summary.failed} failed; errors: {summary.errors or '-'}"
        )
    if step in {"records", "all"}:
        typer.echo(f"wrote {run.write_records(run_config, config)}")


@app.command()
def l4(config: ConfigOption = DEFAULT_RUN_CONFIG) -> None:
    """Layer 4: measurement inputs (SE, power, relevance, reliability covariates)."""
    from regvar.l4_measurement.run import write_measurements

    for path in write_measurements(load_run_config(config), config):
        typer.echo(f"wrote {path}")


@app.command()
def l5(config: ConfigOption = DEFAULT_RUN_CONFIG) -> None:
    """Layer 5: points baseline, stage-1 latent effects, stage-2 pathogenicity."""
    from regvar.l5_model.run import write_model

    for path in write_model(load_run_config(config), config):
        typer.echo(f"wrote {path}")


@app.command()
def l6(
    config: ConfigOption = DEFAULT_RUN_CONFIG,
    reuse_fits: Annotated[
        bool,
        typer.Option(
            "--reuse-fits",
            help="Reuse the existing Layer 6 mixture fits (same scores and fit settings, "
            "checked); redo only priors, points and masking.",
        ),
    ] = False,
) -> None:
    """Layer 6: stratified ACMG calibration (exCALIBR) and the masking experiment."""
    from regvar.l6_calibration.run import write_calibration

    for path in write_calibration(load_run_config(config), config, reuse_fits=reuse_fits):
        typer.echo(f"wrote {path}")


@app.command()
def evaluate(config: ConfigOption = DEFAULT_RUN_CONFIG) -> None:
    """Metrics per stratum, baselines, ablations, robustness, temporal hold-out."""
    import time

    from regvar.evaluation.run import write_evaluation

    def progress(message: str) -> None:
        typer.echo(f"[{time.strftime('%H:%M:%S')}] {message}", err=True)

    for path in write_evaluation(load_run_config(config), config, progress):
        typer.echo(f"wrote {path}")


@app.command()
def l7(config: ConfigOption = DEFAULT_RUN_CONFIG) -> None:
    """Layer 7: ranked output, evidence ledger, report, VCF, model card."""
    from regvar.l7_report.run import write_report

    for path in write_report(load_run_config(config), config):
        typer.echo(f"wrote {path}")


@app.command()
def compare(
    configs: Annotated[
        list[Path], typer.Argument(help="Run configs to compare; the first is the reference.")
    ],
    out: Annotated[
        Path | None, typer.Option(help="Output folder (default data/comparisons/<runs>).")
    ] = None,
    n_bootstraps: Annotated[int, typer.Option(help="Paired bootstrap resamples.")] = 2000,
    min_per_class: Annotated[
        int, typer.Option(help="Labels of each class a gene needs for its own row.")
    ] = 5,
    baselines: Annotated[
        bool,
        typer.Option(
            "--baselines/--no-baselines",
            help="Also score the baselines (AlphaGenome, CADD, LightGBM, ...) on the same "
            "variants and write design-minus-baseline contrasts.",
        ),
    ] = False,
) -> None:
    """Paired comparison of model designs run on the same data (AUROC differences by group)."""
    from regvar.evaluation.compare import write_comparison

    for path in write_comparison(configs, out, n_bootstraps, min_per_class, baselines):
        typer.echo(f"wrote {path}")
