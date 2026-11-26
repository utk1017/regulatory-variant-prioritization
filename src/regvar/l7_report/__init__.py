"""Layer 7: the interpretable output.

Two answers kept apart: (1) does the variant disrupt the mechanism (signed effect with
uncertainty); (2) is it pathogenic (posterior with uncertainty and the stratum-calibrated ACMG
strength). Plus provenance icons, an evidence ledger, rank uncertainty and warning flags, written
as Parquet/TSV, per-variant JSON, VCF, an HTML report and a model card.
"""
