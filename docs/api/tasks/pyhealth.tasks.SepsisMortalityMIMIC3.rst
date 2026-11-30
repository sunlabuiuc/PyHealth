Sepsis 28-day Mortality Prediction (MIMIC-III)
================================================

Task for predicting 28-day mortality in adult sepsis patients using
MIMIC-III. Reproduces the sepsis cohort and prediction target of
Li et al., "Unified Auto Clinical Scoring (Uni-ACS) with Interpretable
ML models", Proceedings of Machine Learning Research 182:1-27, 2022
(Machine Learning for Healthcare). See
https://proceedings.mlr.press/v182/li22a.html.

Cohort: adult admissions with ICD-9 99591 (sepsis) or 99592 (severe
sepsis), earliest qualifying admission per patient.

Label: death within 28 calendar days of admission.

Features: 11 variables (age, gender, three ICD-9-prefix history flags,
six lab medians during the admission).

The full Uni-ACS method (converting SHAP values from a trained model
into an additive integer clinical score) is demonstrated in the
accompanying example script
``examples/mimic3_sepsis_mortality_gb.py``.

.. autoclass:: pyhealth.tasks.SepsisMortalityMIMIC3
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.tasks.sepsis_mortality_mimic3._build_cohort
