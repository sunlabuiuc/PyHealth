pyhealth.datasets.GWASProxySimDataset
=====================================

A simulated cohort for studying genome-wide association studies (GWAS) that are
run on a *machine-learned proxy phenotype*. Nothing needs to be downloaded:
the first time the dataset is pointed at an empty folder it simulates a cohort
and writes the files it needs there.

It reproduces the simulation framework of Mukherjee et al. (2025), `Causal
considerations can determine the utility of machine learning assisted GWAS
<https://proceedings.mlr.press/v287/mukherjee25a.html>`_ (CHIL 2025). The
authors' own simulation code is at
`insitro/causal_considerations_ml_assisted_gwas
<https://github.com/insitro/causal_considerations_ml_assisted_gwas>`_. Our code
is written independently, but its defaults and data-generating recipe follow
theirs.

Each simulated person has genotypes, biomarkers and a target phenotype. A
proxy model is trained to predict the phenotype from the biomarkers, and a GWAS
is then run on the proxy's predictions. Because the data is simulated, the
truly causal variants are known, so the GWAS can be scored with the true
positive rate (TPR) and false discovery rate (FDR) from
:mod:`pyhealth.metrics.gwas_discovery`.

Five causal architectures are supported (``SimConfig.scenario``):

- ``upstream``: genotype -> biomarkers -> phenotype
- ``upstream_direct``: as above, plus a direct genotype -> phenotype path
- ``downstream``: genotype -> phenotype -> biomarkers
- ``downstream_direct``: as above, plus direct genotype -> biomarker paths
- ``downstream_mixed``: as ``downstream_direct``, but only the first
  ``SimConfig.n_bypass_biomarkers`` biomarkers get direct paths (our extension,
  used to evaluate :class:`pyhealth.models.CausalGatedImputer`)

The default task is :class:`pyhealth.tasks.PhenotypeImputation`. See
``examples/gwas_proxy_sim_phenotype_imputation_mlp.py`` for a worked example
that compares linear, gradient-boosted-tree and MLP proxies.

.. autoclass:: pyhealth.datasets.GWASProxySimDataset
    :members:
    :undoc-members:
    :show-inheritance:

Simulator
---------

The simulator itself uses only numpy and can be used without PyHealth.

.. autoclass:: pyhealth.datasets.gwas_simulator.SimConfig
    :members:
    :undoc-members:

.. autoclass:: pyhealth.datasets.gwas_simulator.SimData
    :members:
    :undoc-members:

.. autofunction:: pyhealth.datasets.gwas_simulator.simulate
