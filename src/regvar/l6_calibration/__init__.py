"""Layer 6: calibration of the pathogenicity score to ACMG evidence points, per evidence stratum.

exCALIBR fits a multi-sample skew-normal mixture to the scores of three samples: ClinVar
pathogenic, ClinVar benign and the gnomAD population sample (an unlabelled mixture). The prior
is estimated from the population sample, likelihood ratios come from the pathogenic and benign
mixtures, and a strength is assigned only if at least 95% of bootstrap fits reach it.
"""
