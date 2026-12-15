MGUS2 competing risks
=====================

.. automodule:: pyhealth.tasks.competing_risks_mgus2
    :members:
    :no-imported-members:
    :show-inheritance:

Each patient of :class:`~pyhealth.datasets.MGUS2Dataset` gives one sample.
The label is the first event after diagnosis: 1 for progression to a plasma
cell malignancy, 2 for death without progression and 0 for censoring. Time is
in months. A patient who progresses and dies later counts as a progression at
the progression time.

``feature_set`` selects all six covariates, the demographic ones (age, sex,
year of diagnosis) or the laboratory ones (hemoglobin, creatinine,
monoclonal spike). ``death_as_censoring=True`` labels a death without
progression as censored, which leaves a single event. ``max_followup``
censors every longer time at a fixed number of months. Missing values stay
NaN and are flagged in ``missing_mask``.

Fit :class:`~pyhealth.tasks.competing_risks.CompetingRisksPreprocessor` on
the training patients only, so that imputation and scaling never see the
test split. The processed samples work with
:class:`~pyhealth.models.neural_fine_gray.NeuralFineGray` and
:class:`~pyhealth.models.deephit.DeepHit`.
