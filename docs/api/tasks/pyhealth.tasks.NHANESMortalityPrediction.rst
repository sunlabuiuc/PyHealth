pyhealth.tasks.NHANESMortalityPrediction
========================================

Paper: Song, Yin, et al., `MotionAge: A Deep Learning Framework for
Biological Age Prediction from Wearable Activity
<https://openreview.net/pdf?id=xGw1o9acWa>`_.

5-year all-cause mortality prediction from NHANES accelerometer data,
following MotionAge.

The task cuts each participant's 5-minute epochs into windows and keeps the
ones with enough worn epochs. Each window is one sample, labeled 1 if the
participant died within ``followup_months`` of the NHANES interview.
Survivors with shorter follow-up are skipped.

With ``cause`` set to one of the NCHS leading causes of death (for example
``"heart"`` or ``"cancer"``), only deaths whose underlying cause
(``ucod_leading`` in the linked mortality file) is that cause are labeled 1.
Deaths from other causes within the horizon are labeled 0, and deaths within
the horizon that have no cause data are skipped. Every eligible survivor in
the 2003-2004 and 2005-2006 linked mortality files is followed for at least
155 months, so for ``followup_months`` up to 155 no survivor is skipped, and
the share of participants labeled 1 is then an estimate of the cumulative
incidence of the cause at the horizon.

All windows from a participant share one label. Split by participant with
``set_task(task, split=PatientSplit(...))``, and average each participant's
window probabilities to get one prediction per person.

The label is ``binary``, so the trainer reports binary metrics such as
``pr_auc`` and ``roc_auc``.

Task parameters:

- seq_len: int, default=1008 (3.5 days; 288 is one day)
- stride: int or None, default=None (same as seq_len)
- min_coverage: float, default=0.3
- followup_months: int, default=60
- covariate_set: ``"clinical"`` (age, BMI, waist, blood pressure, sex,
  income), ``"age_sex"``, or None for activity only; default="clinical"
- wear_aware: bool, default=True
- cause: str or None, default=None (all-cause mortality); for one cause,
  ``"heart"``, ``"cancer"``, ``"chronic_lower_respiratory"``,
  ``"accidents"``, ``"cerebrovascular"``, ``"alzheimers"``, ``"diabetes"``,
  ``"influenza_pneumonia"``, ``"kidney"`` or ``"other"``, the keys of
  ``LEADING_CAUSES`` in ``pyhealth.tasks.nhanes_mortality_prediction``,
  which maps each name to its NCHS UCOD_LEADING code

.. autoclass:: pyhealth.tasks.NHANESMortalityPrediction
    :members:
    :undoc-members:
    :show-inheritance:
