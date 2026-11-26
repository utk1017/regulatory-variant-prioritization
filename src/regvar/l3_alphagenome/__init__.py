"""Layer 3: AlphaGenome 2 predictions as computational evidence.

plan (offline, after the condition list is cached) -> score (network, cached, resumable) ->
records (offline). Predictions never change lab evidence: they fill gaps and, where lab data
exist, serve only to calibrate AlphaGenome's reliability.
"""
