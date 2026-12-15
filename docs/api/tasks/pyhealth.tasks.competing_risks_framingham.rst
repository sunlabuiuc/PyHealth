Framingham competing risks
==========================

.. automodule:: pyhealth.tasks.competing_risks_framingham
    :members:
    :no-imported-members:
    :show-inheritance:

Each participant of :class:`~pyhealth.datasets.FraminghamDataset` gives one
sample. The baseline exam is the exam with the smallest ``time``. The label
is the first event after it: 1 for cardiovascular disease, 2 for death
without cardiovascular disease and 0 for censoring. Time is the number of
days from the baseline exam plus one day, which keeps an event on the day of
the exam at a positive time. The loader released with the Neural Fine-Gray
paper gives the same times and codes death as 1 and cardiovascular disease
as 2.

The features are the 18 covariates of ``FRAMINGHAM_FEATURES`` at the baseline
exam. Missing values stay NaN and are flagged in ``missing_mask``.
``fill_from_later_exams=True`` takes a value missing at baseline from the
first later exam that has it, as the loader of the paper does. On the
teaching dataset this fills 456 of the 675 values missing at baseline. The
default keeps to the baseline exam, because a value measured years later is
not known at baseline. ``death_as_censoring=True`` labels a death without
cardiovascular disease as censored, which leaves a single event.
``include_prevalent=False`` leaves out the participants whose cardiovascular
disease is recorded on the day of the baseline exam, 161 in the teaching
dataset.

Fit :class:`~pyhealth.tasks.competing_risks.CompetingRisksPreprocessor` on
the training participants only, so that imputation and scaling never see the
test split. The processed samples work with
:class:`~pyhealth.models.neural_fine_gray.NeuralFineGray` and
:class:`~pyhealth.models.deephit.DeepHit`.
