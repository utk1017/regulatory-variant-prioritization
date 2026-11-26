"""Layer 4: turn evidence records into likelihood inputs for the Layer 5 model.

No hand-made weights. Each present result enters with its own effect and standard error;
tested-nulls are weighted by the power the test had; context relevance becomes a mixture level
(the model learns how informative each level is); AlphaGenome records carry their reliability
covariates; every channel gets an assay tier for the ordered noise prior.
"""
