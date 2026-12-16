pyhealth.tasks.NHANESAccelMortalityPrediction
=============================================

Paper: Song, Yin, et al., `MotionAge: A Deep Learning Framework for
Biological Age Prediction from Wearable Activity
<https://openreview.net/pdf?id=xGw1o9acWa>`_, MLHC 2026.

All-cause mortality prediction for
:class:`~pyhealth.datasets.NHANESAccelDataset`, the NHANES 2003-2006 hip
accelerometer data in 5-minute epochs.

Use :class:`~pyhealth.tasks.NHANESMortalityPrediction` with the file-backed
dataset for MotionAge's separate intensity, hour, day and wear inputs.
This task instead reads activity events and builds one multichannel
``signal`` for PyHealth's RNN. It can vary the wear threshold at task time
without rebuilding the dataset or changing the inputs expected by MotionAge.

Each participant's epochs are placed on a regular grid, so epochs missing
from the recording count as not worn, and cut into windows. A window with
enough worn epochs becomes one sample. Its ``signal`` input has one row per
epoch: the log activity count, the worn flag, and the time of day and a
weekend flag. The label is 1 when the participant died within
``followup_months`` of the accelerometer exam, 0 when they were followed for
the whole horizon without dying within it, and participants followed for
less time are skipped.

Set ``use_wear_mask=False`` to drop the worn flag, the ablation in
``examples/nhanes_accel_mortality_rnn.py``: non-wear then looks the same as
zero activity.

All windows of a participant share one label, so split by participant with
``set_task(task, split=PatientSplit(...))``, and average a participant's
window probabilities to get one prediction per person.

Task parameters:

- seq_len: int, default=1008 (3.5 days; 288 is one day)
- stride: int or None, default=None (same as seq_len)
- min_coverage: float, default=0.3
- min_epoch_wear: float, default=0.6
- followup_months: int, default=60
- min_age: float or None, default=None
- use_wear_mask: bool, default=True
- time_features: bool, default=True
- include_demographics: bool, default=False (adds age and a female flag)
- from_exam: bool, default=True (False counts from the interview)

.. autoclass:: pyhealth.tasks.NHANESAccelMortalityPrediction
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.tasks.nhanes_accel_mortality.mortality_label
