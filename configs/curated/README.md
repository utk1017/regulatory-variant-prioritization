# Curated tables

These tables are written by hand and reviewed by the project's biologist. Every row needs a source or rationale.

## `panel.tsv`

One row per gene–disease pair in the analysis panel.

| Column | Meaning |
|---|---|
| `gene_symbol`, `gene_id` | HGNC symbol and Ensembl gene ID (GRCh38) |
| `disease_id`, `disease_label` | MONDO (preferred) or OMIM ID, and its name |
| `mechanism` | `loss_of_function`, `gain_of_function` or `unknown`. Per gene–disease pair, e.g. germline TERT is loss of function |
| `inheritance` | ClinGen codes: `AD`, `AR`, `SD` (semidominant) or `XL` |
| `kircher_element` | Kircher 2019 element name if the gene has saturation-MPRA data; otherwise empty |
| `extra_regions` | Distal elements known to regulate the gene, outside its own window, as `chrom:start-end`, `;`-separated (GRCh38, 1-based). Example: the ZRS enhancer for SHH, about 1 Mb away. Variants there are assigned to this gene as `distal` |
| `selection` | `kircher` or `clinvar_noncoding` (why the pair is in the panel) |
| `notes` | Free text, e.g. sources for the mechanism or inheritance |

## `disease_tissue.tsv`

Disease → relevant tissues and cell types. Layer 4 uses it to weight evidence relevance.

| Column | Meaning |
|---|---|
| `disease_id` | Matches `panel.tsv` |
| `context_curie`, `context_label` | UBERON tissue or CL cell type |
| `relevance` | `primary` or `secondary` |
| `rationale` | Why this tissue or cell type matters for the disease |

## `context_map.tsv`

Every context string a source reports (cell line, tissue or biosample) → ontology terms.

| Column | Meaning |
|---|---|
| `source`, `source_context` | Source name (as in `sources.yaml`) and the string it reports |
| `context_curie`, `context_label` | Cellosaurus (cell lines), UBERON or CL |
| `species` | `human` or `mouse` |
| `human_proxy_curie` | For non-human or unusual contexts: the closest human CL/UBERON term |
| `alphagenome_ontology_curie` | Ontology term used to select AlphaGenome tracks |
| `match_quality` | Default quality of the AlphaGenome track match: `exact`, `parent`, `proxy` or `none` |
| `notes` | Free text |
