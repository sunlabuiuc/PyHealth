pyhealth.tasks.PhenotypeImputation
==================================

Predict a target phenotype (a single real number) from biomarkers. The trained
model is then used to fill in ("impute") the phenotype for people who only have
biomarkers. Works with :class:`pyhealth.datasets.GWASProxySimDataset`.

Run the task once with ``cohort="labeled"`` to get training samples and once
with ``cohort="unlabeled"`` to get the people whose phenotype will be imputed.

.. autoclass:: pyhealth.tasks.PhenotypeImputation
    :members:
    :undoc-members:
    :show-inheritance:
