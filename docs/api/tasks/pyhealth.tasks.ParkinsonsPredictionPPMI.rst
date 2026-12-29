pyhealth.tasks.ParkinsonsPredictionPPMI
=======================================

Multimodal Parkinson's disease case/control classification task built on
:class:`~pyhealth.datasets.PPMIDataset`, following `Makarious et al. (npj
Parkinson's Disease 2022) <https://doi.org/10.1038/s41531-022-00288-w>`_.

Supports any non-empty subset of ``("clinical", "genetics", "transcriptomics")``
for single-modality and multimodal ablation studies, plus optional WGS ancestry
confounders (``include_confounders=True``) for OLS residualization inside
:class:`~pyhealth.models.GenoMLClassifier`. Missing entries remain ``NaN`` so
that imputation is fit strictly on the training split without data leakage.

.. autoclass:: pyhealth.tasks.ParkinsonsPredictionPPMI
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.tasks.parkinsons_ppmi.parse_modality_vector
