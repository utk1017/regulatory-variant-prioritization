"""`regvar fetch-regions`: query remote sources for the panel regions only (network step)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import httpx
import polars as pl

from regvar.config import RunConfig, load_sources
from regvar.manifest import new_manifest, write_manifest
from regvar.paths import DataLayout
from regvar.sources import gnomad, phylop, reference
from regvar.sources.fetch import new_client
from regvar.sources.raw import raw_file

FETCHERS: dict[str, Callable[[pl.DataFrame, httpx.Client], pl.DataFrame]] = {
    "gnomad": gnomad.fetch_regions,
    "reference": reference.fetch_regions,
}


def panel_regions_path(layout: DataLayout, run_id: str) -> Path:
    return layout.run(run_id, "l0") / "panel_regions.parquet"


BASELINES = ("cadd", "regbase", "avi")


def fetch_regional(source: str, config: RunConfig, config_path: Path, sources_path: Path) -> Path:
    if source == "eqtl_catalogue":
        return fetch_qtl(config, config_path, sources_path)
    if source in BASELINES:
        return fetch_baseline(source, config, config_path, sources_path)
    registry = load_sources(sources_path)
    if source not in FETCHERS and source != "phylop":
        raise ValueError(f"fetch-regions does not know source {source!r}")
    layout = DataLayout(config.data_dir)
    regions_path = panel_regions_path(layout, config.run_id)
    if not regions_path.exists():
        raise FileNotFoundError(f"{regions_path} missing; run `regvar l0 panel` first")
    regions = pl.read_parquet(regions_path)
    if source == "phylop":
        url = registry.get(source).url_template
        assert url is not None  # enforced by the Source model for remote sources
        table = phylop.fetch_regions(regions, url)
    else:
        with new_client() as client:
            table = FETCHERS[source](regions, client)
    out = layout.regional(config.run_id, source)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(out)
    manifest = new_manifest(
        f"fetch_regions:{source}",
        config.run_id,
        config_path=config_path,
        inputs=[regions_path],
        sources={source: registry.get(source).version},
    )
    manifest.counts = {"rows": table.height}
    write_manifest(manifest, out.parent / source, outputs=[out])
    return out


def fetch_baseline(source: str, config: RunConfig, config_path: Path, sources_path: Path) -> Path:
    """Baseline scores at the Layer 0 variant positions -> regional/<source>.parquet."""
    from regvar.sources import baselines

    registry = load_sources(sources_path)
    layout = DataLayout(config.data_dir)
    variants_path = layout.run(config.run_id, "l0") / "variants.parquet"
    variants = pl.read_parquet(variants_path).unique("variant_key")
    inputs = [variants_path]
    url = registry.get(source).url_template
    absent = 0
    if source == "cadd":
        assert url is not None
        table = baselines.fetch_tabix(variants, url, baselines.CADD)
    elif source == "regbase":
        if baselines.REGBASE is None or not url or url.startswith("pin"):
            raise RuntimeError(
                "regBase: pin its tabix URL in configs/sources.yaml and its column layout "
                "(baselines.REGBASE) before fetching"
            )
        chain = raw_file(layout, "liftover_hg38_hg19", "hg38ToHg19.over.chain.gz")
        inputs.append(chain)
        table = baselines.fetch_tabix(variants, url, baselines.REGBASE, chain=chain)
    else:
        from regvar.l3_alphagenome.client import load_api_key

        # one API call per variant, and the evaluation scores labelled variants only
        variants = variants.filter(pl.col("is_labelled").fill_null(False))
        table, absent = baselines.fetch_avi(variants, config.evaluation.avi_scorer, load_api_key())
    out = layout.regional(config.run_id, source)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(out)
    manifest = new_manifest(
        f"fetch_regions:{source}",
        config.run_id,
        config_path=config_path,
        inputs=inputs,
        sources={source: registry.get(source).version},
    )
    manifest.counts = {"variants": variants.height, "scored": table.height}
    if absent:
        manifest.counts["not_in_atlas"] = absent
    write_manifest(manifest, out.parent / source, outputs=[out])
    return out


def fetch_qtl(config: RunConfig, config_path: Path, sources_path: Path) -> Path:
    """eQTL Catalogue expression / splicing QTLs at the panel's common variants.

    Needs Layer 0 variants (positions) and the gnomAD extract (to know which are common).
    """
    from regvar.l0_intake.panel import load_disease_tissue, load_panel
    from regvar.ontology import Ontology
    from regvar.sources import eqtl_catalogue
    from regvar.sources.fetch import read_fetch_record

    registry = load_sources(sources_path)
    layout = DataLayout(config.data_dir)
    variants_path = layout.run(config.run_id, "l0") / "variants.parquet"
    gnomad_path = layout.regional(config.run_id, "gnomad")
    (metadata_name,) = read_fetch_record(layout, "eqtl_catalogue_metadata").files
    inputs = [
        variants_path,
        gnomad_path,
        config.curated.panel,
        config.curated.disease_tissue,
        raw_file(layout, "eqtl_catalogue_metadata", metadata_name),
    ]
    panel = load_panel(config.curated.panel)
    gene_contexts = panel.select("gene_id", "disease_id").join(
        load_disease_tissue(config.curated.disease_tissue, panel), on="disease_id"
    )
    ontology = Ontology.from_files(
        raw_file(layout, "uberon", "uberon-basic.obo"),
        raw_file(layout, "cell_ontology", "cl-basic.obo"),
    )
    relevant = eqtl_catalogue.select_datasets(
        eqtl_catalogue.parse_metadata(inputs[-1]), gene_contexts, ontology, per_gene=None
    )
    common = (
        pl.read_parquet(variants_path)
        .join(pl.read_parquet(gnomad_path).select("variant_key", "af"), on="variant_key")
        .filter(pl.col("af") >= config.evidence.qtl_min_af)
        .select("variant_key", "gene_id", "chrom", "pos", "ref", "alt")
        .unique()
    )
    url_template = registry.get("eqtl_catalogue").url_template
    assert url_template is not None
    # Check which relevant datasets publish full statistics before picking the best N, so an
    # unusable dataset is replaced by the next-best one instead of leaving a hole.
    with new_client() as client:
        relevant, filtered_only = eqtl_catalogue.with_full_sumstats(relevant, url_template, client)
    selection = eqtl_catalogue.top_per_gene(relevant, config.evidence.qtl_datasets_per_gene)
    table = eqtl_catalogue.fetch(common, selection, url_template)

    out = layout.regional(config.run_id, "eqtl_catalogue")
    datasets_out = out.with_name("eqtl_catalogue_datasets.parquet")
    out.parent.mkdir(parents=True, exist_ok=True)
    table.write_parquet(out)
    selection.write_parquet(datasets_out)
    manifest = new_manifest(
        "fetch_regions:eqtl_catalogue",
        config.run_id,
        config_path=config_path,
        inputs=inputs,
        sources={"eqtl_catalogue": registry.get("eqtl_catalogue").version},
    )
    if filtered_only:
        manifest.warnings.append(
            f"{len(filtered_only)} relevant datasets publish no full summary statistics and were "
            "skipped (in release 8 this includes every splicing dataset)"
        )
    manifest.counts = {
        "common_variant_genes": common.height,
        "datasets": selection["dataset_id"].n_unique(),
        "records": table.height,
    }
    write_manifest(manifest, out.parent / "eqtl_catalogue", outputs=[out, datasets_out])
    return out
