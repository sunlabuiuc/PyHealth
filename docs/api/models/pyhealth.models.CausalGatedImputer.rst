pyhealth.models.CausalGatedImputer
===================================

Gated phenotype imputer for ML-assisted GWAS (Mukherjee et al., CHIL 2025).
One learnable gate per biomarker feeds a linear predictor, trained with a
regression loss plus a penalty on correlation with suspected bypass variants
(variants that move a biomarker but not the phenotype).

.. autoclass:: pyhealth.models.CausalGatedImputer
    :members:
    :undoc-members:
    :show-inheritance:
