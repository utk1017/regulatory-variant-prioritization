# regvar pipeline DAG. Each rule is one `regvar` CLI call; all logic lives in src/regvar.
# Dry run: `pixi run dag`. Full run: `pixi run pipeline`.

import yaml

configfile: "configs/run_v1.yaml"

CONFIG = workflow.configfiles[0]
DATA = config.get("data_dir", "data")
RUN = f"{DATA}/runs/{config['run_id']}"

with open("configs/sources.yaml", encoding="utf-8") as handle:
    SOURCES = yaml.safe_load(handle)["sources"]

DOWNLOADS = [s["name"] for s in SOURCES if s["access"] == "download"]
REGIONAL = [s["name"] for s in SOURCES if s.get("regional")]
AFTER_VARIANTS = ["eqtl_catalogue", "cadd", "regbase", "avi"]  # queried at L0 variant positions


def raw(step):
    """Fetch manifests of the downloaded sources a step reads."""
    return [f"{DATA}/raw/{s['name']}/manifest.json"
            for s in SOURCES if s["access"] == "download" and step in s["used_by"]]


def regional(step):
    """Region extracts of the remote sources a step reads."""
    return [f"{RUN}/regional/{s['name']}.parquet"
            for s in SOURCES if s["name"] in REGIONAL and step in s["used_by"]]


CURATED = list(config["curated"].values())


rule all:
    input:
        f"{RUN}/l7/report/index.html",
        f"{RUN}/evaluate/metrics.parquet",


rule fetch:
    output: f"{DATA}/raw/{{source}}/manifest.json"
    wildcard_constraints: source="|".join(DOWNLOADS)
    shell: "regvar fetch {wildcards.source} --config {CONFIG}"


rule l0_panel:
    input: raw("l0"), CURATED
    output: f"{RUN}/l0/panel_regions.parquet", f"{RUN}/l0/gene_context.parquet"
    shell: "regvar l0 panel --config {CONFIG}"


rule fetch_regions:
    input: f"{RUN}/l0/panel_regions.parquet"
    output: f"{RUN}/regional/{{source}}.parquet"
    wildcard_constraints: source="|".join(s for s in REGIONAL if s not in AFTER_VARIANTS)
    shell: "regvar fetch-regions {wildcards.source} --config {CONFIG}"


rule fetch_qtl:
    input: f"{RUN}/l0/variants.parquet", f"{RUN}/regional/gnomad.parquet", raw("l1")
    output: f"{RUN}/regional/eqtl_catalogue.parquet"
    shell: "regvar fetch-regions eqtl_catalogue --config {CONFIG}"


rule fetch_baseline:  # network: CADD / regBase (remote tabix), AVI (Atlas API)
    input: f"{RUN}/l0/variants.parquet", raw("evaluate")
    output: f"{RUN}/regional/{{source}}.parquet"
    wildcard_constraints: source="cadd|regbase|avi"
    shell: "regvar fetch-regions {wildcards.source} --config {CONFIG}"


rule l0_variants:
    input: rules.l0_panel.output, raw("l0"), regional("l0")
    output: f"{RUN}/l0/variants.parquet"
    shell: "regvar l0 variants --config {CONFIG}"


rule l1:
    input: rules.l0_variants.output, raw("l1"), regional("l1")
    output: f"{RUN}/l1/evidence.parquet"
    shell: "regvar l1 --config {CONFIG}"


rule l2:
    input: rules.l1.output
    output: f"{RUN}/l2/availability.parquet", f"{RUN}/l2/alphagenome_queues.parquet", f"{RUN}/l2/strata.parquet"
    shell: "regvar l2 --config {CONFIG}"


rule l3:  # network step: AlphaGenome 2 API (cached under data/cache/alphagenome, resumable)
    input: rules.l2.output, rules.l0_panel.output
    output: f"{RUN}/l3/evidence_alphagenome.parquet"
    shell: "regvar l3 all --config {CONFIG}"


rule l4:
    input: rules.l1.output, rules.l2.output, rules.l3.output, rules.l0_panel.output
    output: f"{RUN}/l4/measurements.parquet", f"{RUN}/l4/variants.parquet"
    shell: "regvar l4 --config {CONFIG}"


rule l5:
    input: rules.l4.output, rules.l0_variants.output
    output:
        f"{RUN}/l5/points.parquet",
        f"{RUN}/l5/stage1_effects.parquet",
        f"{RUN}/l5/scores.parquet",
    shell: "regvar l5 --config {CONFIG}"


rule l6:
    input: rules.l5.output, rules.l4.output
    output: f"{RUN}/l6/calibration.parquet", f"{RUN}/l6/masking_summary.json"
    shell: "regvar l6 --config {CONFIG}"


rule evaluate:
    input: rules.l5.output, rules.l6.output, regional("evaluate")
    output: f"{RUN}/evaluate/metrics.parquet"
    shell: "regvar evaluate --config {CONFIG}"


rule l7:
    input: rules.l5.output, rules.l6.output, rules.evaluate.output
    output: f"{RUN}/l7/report/index.html", f"{RUN}/l7/variants.parquet"
    shell: "regvar l7 --config {CONFIG}"
