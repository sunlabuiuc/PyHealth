pyhealth.metrics.gwas_discovery
===============================

Metrics for judging a genetic association study (GWAS) that is run on a
model-imputed phenotype. Prediction accuracy alone does not say whether the
discoveries are valid, so these functions score the study against known causal
variants:

- **TPR** (true positive rate): the share of truly causal variants found.
- **FDR** (false discovery rate): the share of discoveries that are not causal.

They work on plain numpy arrays. See Mukherjee et al. (2025), `Causal
considerations can determine the utility of machine learning assisted GWAS
<https://proceedings.mlr.press/v287/mukherjee25a.html>`_.

.. code-block:: python

    from pyhealth.metrics import discovery_metrics, marginal_association_pvalues

    pvalues = marginal_association_pvalues(genotypes, proxy_phenotype)
    discovery_metrics(pvalues, is_causal)   # {'tpr': 0.8, 'fdr': 0.0, ...}

.. currentmodule:: pyhealth.metrics.gwas_discovery

.. autofunction:: marginal_association_pvalues

.. autofunction:: discovery_metrics

.. autofunction:: correlation_decomposition

.. autofunction:: expected_discovery_bounds
