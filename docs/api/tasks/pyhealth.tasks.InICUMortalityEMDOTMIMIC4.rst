pyhealth.tasks.InICUMortalityEMDOTMIMIC4
========================================

In-ICU mortality predicted 24 hours after ICU admission on MIMIC-IV, with an
estimated calendar year per sample (``est_year``), for evaluating models over time
with EMDOT (Zhou, Chen & Lipton, "Evaluating Model Performance in Medical Datasets
Over Time", CHIL 2023). There is one sample per patient: the first ICU stay. The
task runs on :class:`~pyhealth.datasets.MIMIC4EHRDataset` with its own config
(``EMDOT_CONFIG``), which adds the ``services`` and ``emar`` tables and four
mimic-code first-day tables (``first_day_vitalsign``, ``first_day_lab``,
``first_day_sofa``, ``first_day_rrt``), read from a ``derived/`` folder.

The task works in two steps. Without ``feature_spec``, it returns one record per
patient, used by
:func:`~pyhealth.tasks.in_icu_mortality_emdot_mimic4.cohort_summary` (cohort
counts) and :func:`~pyhealth.tasks.in_icu_mortality_emdot_mimic4.select_features`
(feature selection). The model inputs can then be built in one of two ways: run
the task a second time with the resulting ``feature_spec``, or call
:func:`~pyhealth.tasks.in_icu_mortality_emdot_mimic4.vectorize` on the records
from the first pass, which avoids reading the data again. If :func:`vectorize` is 
called, ensure that only kept records (``excluded_at`` is None) are passed to it. 
Either way, the inputs are raw and unscaled, so scaling can be fitted after the 
patients are split by year. 
``examples/mimic4_in_icu_mortality_emdot_logistic_regression.py`` runs the
full experiment with :class:`~pyhealth.models.LogisticRegression`, using the
single-pass approach.

.. autoclass:: pyhealth.tasks.InICUMortalityEMDOTMIMIC4
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.tasks.in_icu_mortality_emdot_mimic4.cohort_summary

.. autofunction:: pyhealth.tasks.in_icu_mortality_emdot_mimic4.select_features

.. autofunction:: pyhealth.tasks.in_icu_mortality_emdot_mimic4.vectorize

.. autofunction:: pyhealth.tasks.in_icu_mortality_emdot_mimic4.estimate_year

.. autodata:: pyhealth.tasks.in_icu_mortality_emdot_mimic4.EMDOT_CONFIG
    :annotation:

.. autodata:: pyhealth.tasks.in_icu_mortality_emdot_mimic4.EMDOT_TABLES
    :annotation: