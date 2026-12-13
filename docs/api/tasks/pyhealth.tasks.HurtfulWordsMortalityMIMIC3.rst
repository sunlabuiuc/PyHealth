pyhealth.tasks.HurtfulWordsMortalityMIMIC3
==========================================

Predict in-hospital mortality from the first 48 hours of ICU documentation.
The task uses :class:`~pyhealth.datasets.MIMIC3Dataset` with ``noteevents``
in addition to its default patient, admission, and ICU stay tables.

Cohort and features
-------------------

The label is the admission's binary ``hospital_expire_flag``. Eligible ICU
stays have at least one nursing or physician note with a recorded chart time.
The window starts at ICU admission and ends at the earliest of 48 hours, ICU
discharge, hospital discharge, or death when their timestamps are available.
Notes marked as errors are excluded. De-identification markers are replaced
with the tokenizer's unknown token.

Each sample contains the 30 newest BERT chunks at most, ``acuity`` in age,
OASIS, SAPS II, and SOFA order, and the binary label. Age is capped at 90.
Optional acuity scores must be calculated from the observation window. Missing
scores enter processing as NaN. With ``set_task(..., split=PatientSplit(...))``,
the acuity processor fits normalization on training patients and imputes missing
values on the normalized scale. Patient and stay IDs, gender, language,
ethnicity, and insurance are retained as metadata for evaluation.

Masking and manual check
------------------------

The five ``masking_arm`` values are ``original``, ``pronoun``,
``race_ethnicity``, ``combined``, and ``placebo``. Context rules preserve
phrases such as ``black stool``. Substitution is in place at the WordPiece
level, so it preserves the chunk boundaries and 30-chunk cap. The placebo
uses neutral words up to the combined mask count where eligible positions
are available.

.. code-block:: bash

    python -m examples.mimic3_hurtful_words_mortality_bert --synthetic

The offline example prints AUROC and AUPRC per masking arm and paired
patient-bootstrap changes against the original arm. For a real run, replace
``--synthetic`` with the local MIMIC-III directory containing ``PATIENTS``,
``ADMISSIONS``, ``ICUSTAYS``, and ``NOTEEVENTS`` as CSV or gzip CSV files.

Source: `Hurtful Words, Zhang et al. (2020) <https://arxiv.org/abs/2003.11515>`_.

API Reference
-------------

.. autoclass:: pyhealth.tasks.HurtfulWordsMortalityMIMIC3
    :members:
    :show-inheritance:
