Framingham competing first events
=================================

.. automodule:: pyhealth.tasks.competing_risks_framingham
    :members:
    :show-inheritance:

The task reads each participant's earliest examination of
:class:`pyhealth.datasets.FraminghamDataset` and labels the first of
cardiovascular disease (1, the paper's primary outcome) and death without
prior CVD (2, the competing risk); 0 is censoring. Follow-up runs from the exam
day to the event or to the end of follow-up, shifted by one day as in the
reference loader, in days (default) or years.

Two switches drive the example ablations: ``covariates`` selects the paper's 18
baseline covariates or the 7 Framingham risk-score covariates, and
``competing=False`` turns death into censoring so that a single-risk CVD model
can be compared with the competing-risk model on identical patients.

Missing baseline values stay NaN with a matching ``missing_mask``; nothing is
backfilled from later examinations. Split patients before fitting
:class:`pyhealth.tasks.CompetingRisksPreprocessor`.
