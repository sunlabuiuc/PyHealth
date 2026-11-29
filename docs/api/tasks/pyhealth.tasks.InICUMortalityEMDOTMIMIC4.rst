pyhealth.tasks.InICUMortalityEMDOTMIMIC4
========================================

In-ICU mortality predicted 24 hours after ICU admission on MIMIC-IV, with an
estimated calendar year per sample (``est_year``), for evaluating models over
time with EMDOT (Zhou, Chen & Lipton, "Evaluating Model Performance in
Medical Datasets Over Time", MLHC 2023). One sample per patient: the first
ICU stay. It runs on :class:`~pyhealth.datasets.MIMIC4EHRDataset` with its
own config (``EMDOT_CONFIG``), which adds the ``services`` and ``emar``
tables and four mimic-code first-day tables (``first_day_vitalsign``,
``first_day_lab``, ``first_day_sofa``, ``first_day_rrt``) read from a
``derived/`` folder.

The task runs twice: the first pass returns one record per patient for
:func:`~pyhealth.tasks.in_icu_mortality_emdot_mimic4.cohort_summary` and
:func:`~pyhealth.tasks.in_icu_mortality_emdot_mimic4.select_features`; the
second, with the resulting ``feature_spec``, returns the model inputs, raw
and unscaled, so that scaling can be fitted after splitting the patients by
year. ``examples/mimic4_in_icu_mortality_emdot_logistic_regression.py`` runs
the full experiment with :class:`~pyhealth.models.LogisticRegression`.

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
