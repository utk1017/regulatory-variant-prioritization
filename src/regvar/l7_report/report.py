"""Static HTML report and model card (Jinja2; no external assets, research use only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import polars as pl
from jinja2 import Environment, select_autoescape

from regvar.l7_report.provenance import FLAGS, ICONS, LEGEND

ENV = Environment(autoescape=select_autoescape(default=True), trim_blocks=True, lstrip_blocks=True)

STYLE = """
:root { --fg:#1d232b; --muted:#5b6673; --bg:#ffffff; --panel:#f5f7f9; --line:#dde3e9;
        --accent:#2f6f9f; --warn:#9a5b00; }
@media (prefers-color-scheme: dark) { :root { --fg:#e6ebf0; --muted:#9aa6b2; --bg:#12161b;
        --panel:#1a2027; --line:#2b333c; --accent:#7fb3dc; --warn:#e0a850; } }
body { font: 15px/1.5 system-ui, sans-serif; color: var(--fg); background: var(--bg);
       margin: 0 auto; max-width: 1200px; padding: 24px 16px 64px; }
h1 { font-size: 1.6rem; margin-bottom: 0; } h2 { margin-top: 2.2rem; border-bottom: 1px solid var(--line); }
.muted { color: var(--muted); } .warn { color: var(--warn); }
table { border-collapse: collapse; width: 100%; font-size: 13px; margin: 8px 0 16px; }
th, td { border-bottom: 1px solid var(--line); padding: 4px 6px; text-align: left; vertical-align: top; }
th { background: var(--panel); position: sticky; top: 0; }
.scroll { overflow-x: auto; } code { font-size: 12px; }
.card { background: var(--panel); border: 1px solid var(--line); border-radius: 8px; padding: 12px 16px; margin: 12px 0; }
"""

REPORT = ENV.from_string(
    """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>regvar report {{ run_id }}</title><style>{{ style }}</style></head><body>
<h1>regvar: regulatory variant prioritisation</h1>
<p class="muted">Run {{ run_id }} · {{ created }} · code {{ code_sha[:12] }} ·
<strong>Research use only: not for clinical decision-making.</strong> · <a href="model_card.html">Model card</a></p>

<h2>Summary</h2>
<table><tr><th>Group</th><th>Variants</th><th>Pathogenic</th><th>Benign</th><th>VUS</th></tr>
{% for row in counts %}<tr><td>{{ row.group }}</td><td>{{ row.variants }}</td><td>{{ row.pathogenic }}</td>
<td>{{ row.benign }}</td><td>{{ row.vus }}</td></tr>{% endfor %}</table>

<h2>Calibration per evidence stratum</h2>
{% for s in strata %}<div class="card"><strong>{{ s.stratum }}</strong>:
{% if s.evaluable %}{% if s.prior_source == "fixed" %}fixed prior {{ "%.4f"|format(s.prior) }}{% if s.estimated_prior is not none %} (population estimate {{ ">0.999" if s.estimated_prior > 0.999 else "%.2g"|format(s.estimated_prior) }}, not used){% endif %}{% else %}prior {{ "%.3f"|format(s.prior) }}{% if s.prior_ci95 %} (95% CI {{ "%.3f"|format(s.prior_ci95[0]) }}–{{ "%.3f"|format(s.prior_ci95[1]) }}){% endif %}{% endif %},
{{ s.n_bootstraps }} bootstraps; labels P {{ s.counts.pathogenic }} / B {{ s.counts.benign }}, population {{ s.counts.population }}.
<table><tr><th>Points</th><th>Score from</th><th>to</th></tr>{% for r in s.score_ranges %}
<tr><td>{{ r.points }}</td><td>{{ "%.2f"|format(r["from"]) }}</td><td>{{ "%.2f"|format(r.to) }}</td></tr>{% endfor %}</table>
{% else %}<span class="warn">not evaluable</span> ({{ s.note }}; P {{ s.counts.pathogenic }} / B {{ s.counts.benign }}){% endif %}
</div>{% endfor %}

{% if metrics %}<h2>Evaluation (leave-one-gene-out; per stratum first)</h2>
<div class="scroll"><table><tr><th>Method</th><th>Group</th><th>P / B</th><th>AUROC (95% CI)</th>
<th>AUPRC (95% CI)</th><th>Brier</th><th>Unscored</th></tr>
{% for m in metrics %}<tr><td>{{ m.method }}</td><td>{{ m.group }}</td><td>{{ m.n_pathogenic }} / {{ m.n_benign }}</td>
<td>{% if m.auroc is not none %}{{ "%.3f"|format(m.auroc) }}{% if m.auroc_lo is not none %} ({{ "%.3f"|format(m.auroc_lo) }}–{{ "%.3f"|format(m.auroc_hi) }}){% endif %}{% else %}–{% endif %}</td>
<td>{% if m.auprc is not none %}{{ "%.3f"|format(m.auprc) }}{% if m.auprc_lo is not none %} ({{ "%.3f"|format(m.auprc_lo) }}–{{ "%.3f"|format(m.auprc_hi) }}){% endif %}{% else %}–{% endif %}</td>
<td>{% if m.brier is not none %}{{ "%.3f"|format(m.brier) }}{% else %}–{% endif %}</td><td>{{ m.n_missing }}</td></tr>{% endfor %}
</table></div>
{% for note in notes %}<p class="muted">{{ note }}</p>{% endfor %}{% endif %}

{% if masking %}<h2>Masking experiment (evidence-rich variants, lab evidence hidden)</h2>
<table>{% for k, v in masking.items() %}<tr><th>{{ k }}</th><td>{{ "%.3f"|format(v) if v is float else v }}</td></tr>{% endfor %}</table>{% endif %}

<h2>Top {{ top|length }} in-scope VUS</h2>
<div class="scroll"><table><tr><th>Rank</th>{% for k in topk %}<th>P(top {{ k }})</th>{% endfor %}<th>Gene</th><th>Variant</th>
<th>Region</th><th>Stratum</th><th>P(path) (95% CI)</th><th>Points</th><th>F_expr</th><th>Measured share</th><th>Provenance</th><th>Flags</th></tr>
{% for v in top %}<tr><td>{{ v.rank }}</td>{% for k in topk %}<td>{{ "%.2f"|format(v["p_top" ~ k]) }}</td>{% endfor %}
<td>{{ v.gene_symbol }}</td><td><code>{{ v.variant_key }}</code></td><td>{{ v.region_class }}</td><td>{{ v.stratum }}</td>
<td>{{ "%.3f"|format(v.p_mean) }} ({{ "%.3f"|format(v.p_lo) }}–{{ "%.3f"|format(v.p_hi) }})</td>
<td>{{ v.points if v.points is not none else "–" }} {{ v.strength }}</td>
<td>{{ "%.2f"|format(v.expression_mean) }} ± {{ "%.2f"|format(v.expression_sd) }}</td>
<td>{{ "%.2f"|format(v.measured_share) if v.measured_share is not none else "–" }}</td>
<td>{{ v.provenance }}</td><td class="warn">{{ v.flags }}</td></tr>{% endfor %}</table></div>

<h2>Case studies</h2>
{% for c in cases %}<div class="card"><strong>{{ c.title }}</strong> <code>{{ c.v.variant_key }}</code>
({{ c.v.gene_symbol }}, {{ c.v.region_class }}, {{ c.v.stratum }}{% if c.v.label %}, ClinVar {{ c.v.label }}{% endif %})<br>
Q1 effect: activity {{ "%.2f"|format(c.v.activity_mean) }} ± {{ "%.2f"|format(c.v.activity_sd) }},
expression {{ "%.2f"|format(c.v.expression_mean) }} ± {{ "%.2f"|format(c.v.expression_sd) }},
splicing {{ "%.2f"|format(c.v.splicing_mean) }}<br>
Q2: P(pathogenic) {{ "%.3f"|format(c.v.p_mean) }} ({{ "%.3f"|format(c.v.p_lo) }}–{{ "%.3f"|format(c.v.p_hi) }}),
calibrated {{ c.v.points if c.v.points is not none else "–" }} points ({{ c.v.strength }})<br>
Provenance: {{ c.v.provenance }}
{% if c.ledger %}<table><tr><th>Left out</th><th>Kind</th><th>Δ points</th></tr>{% for l in c.ledger %}
<tr><td>{{ l.modality }}</td><td>{{ l.kind }}</td><td>{{ l.delta_points }}</td></tr>{% endfor %}</table>{% endif %}
</div>{% endfor %}

<h2>Legend</h2><table>{% for state, icon in icons.items() %}<tr><td>{{ icon }}</td><td>{{ state }}</td><td>{{ legend[state] }}</td></tr>{% endfor %}</table>
<h3>Warning flags</h3><table>{% for name, text in flags.items() %}<tr><td><code>{{ name }}</code></td><td>{{ text }}</td></tr>{% endfor %}</table>
</body></html>"""
)

MODEL_CARD = ENV.from_string(
    """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>regvar model card</title>
<style>{{ style }}</style></head><body>
<h1>Model card: regvar {{ run_id }}</h1>
<p class="muted">{{ created }} · code {{ code_sha[:12] }}</p>
<h2>What it does</h2><p>Ranks non-coding SNVs in a Mendelian gene panel by pathogenic relevance. Stage 1 infers whether a
variant changes local regulatory activity, target-gene expression / mRNA level or splicing, from lab measurements and
{{ alphagenome_use | default("only where those are missing,") }} AlphaGenome 2 predictions. Stage 2 turns the effect in the disease direction, conservation
and gene context into P(pathogenic). Layer 6 calibrates that score to ACMG points per evidence stratum with exCALIBR.</p>
{% if design %}<h2>Design of this run</h2><table>{% for d in design %}<tr><th>{{ d.name }}</th><td>{{ d.text }}</td></tr>{% endfor %}</table>{% endif %}
<h2>Intended use</h2><p>Research prioritisation of variants for follow-up. <strong>Not for clinical decision-making.</strong></p>
<h2>Out of scope</h2><ul><li>Coding and splice-site-adjacent variants (assessed by other rules); indels (v1 is SNV-only).</li>
<li>Genes acting through translation (FTL, THPO): kept in the panel, never fitted or calibrated, reported separately.</li>
<li>Complex-trait (GWAS) variants.</li></ul>
<h2>Data</h2><p>{{ data_summary }}</p><table><tr><th>Source</th><th>Version</th></tr>
{% for name, version in sources %}<tr><td>{{ name }}</td><td>{{ version }}</td></tr>{% endfor %}</table>
<h2>Design safeguards</h2><ul>
<li>Allele frequency never enters the score (benign labels are partly frequency-based).</li>
<li>Evidence strata are defined by functional assays only (eQTLs can only test common, benign-leaning variants).</li>
<li>AlphaGenome agreement with lab data never raises a score; its reliability is learned cross-fitted by gene.</li>
<li>All scores are leave-one-gene-out; calibration strengths need ≥95% of bootstraps.</li>
<li>The population sample is treated as an unlabelled mixture, never as benign.</li></ul>
<h2>Performance</h2>{% if metrics %}<table><tr><th>Group</th><th>P / B</th><th>AUROC</th><th>AUPRC</th><th>Brier</th></tr>
{% for m in metrics %}<tr><td>{{ m.group }}</td><td>{{ m.n_pathogenic }} / {{ m.n_benign }}</td>
<td>{{ "%.3f"|format(m.auroc) if m.auroc is not none else "–" }}</td><td>{{ "%.3f"|format(m.auprc) if m.auprc is not none else "–" }}</td>
<td>{{ "%.3f"|format(m.brier) if m.brier is not none else "–" }}</td></tr>{% endfor %}</table>
{% if comparison %}<p>Ranking against the baselines (all in-scope variants, AUROC with 95% CI; leave-one-gene-out):</p>
<table><tr><th>Method</th><th>AUROC</th></tr>{% for m in comparison %}<tr><td>{{ m.method }}</td>
<td>{{ "%.3f"|format(m.auroc) }} ({{ "%.3f"|format(m.auroc_lo) }}–{{ "%.3f"|format(m.auroc_hi) }})</td></tr>{% endfor %}</table>{% endif %}
{% else %}<p>Evaluation not run.</p>{% endif %}
<h2>Limitations</h2><ul><li>ClinVar non-coding labels are sparse and not randomly sampled: read results as relative.</li>
<li>Labels may rest on the same evidence the model uses (flagged; robustness checks exclude them).</li>
<li>AlphaGenome 2 is API-only and may change; scores are cached with SDK version and date. Its predictions are imputed
for many cell types; exploratory tracks are never used.</li>
<li>AVI (baseline only) is trained on allele frequency and therefore circular against benign labels.</li>
<li>AlphaGenome and CADD are licensed for non-commercial use only.</li></ul>
</body></html>"""
)


def render_report(path: Path, context: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    html = REPORT.render(style=STYLE, icons=ICONS, legend=LEGEND, flags=FLAGS, **context)
    path.write_text(html, encoding="utf-8", newline="\n")


def render_model_card(path: Path, context: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(MODEL_CARD.render(style=STYLE, **context), encoding="utf-8", newline="\n")


def records(frame: pl.DataFrame | None) -> list[dict[str, Any]]:
    return [] if frame is None or frame.is_empty() else frame.to_dicts()
