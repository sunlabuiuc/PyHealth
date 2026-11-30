PTB-XL reduced-lead rhythm classification
=========================================

Use this task to measure how removing ECG leads at inference affects the
rhythm branch of `ProtoECGNet <https://proceedings.mlr.press/v298/sethi25a.html>`_.
Each labeled ECG yields a 12-channel waveform, the rhythm labels present in
that recording, the patient ID and the official stratification fold. The task
uses the 16 physician-grouped rhythm codes. ECGs without a rhythm code are
excluded for every lead set.

The full, limb-only and lead-II conditions retain the same channel positions.
Each observed lead keeps its original preprocessed values. Zeros simulate
missing information in an existing recording. Measurements from a different
device or electrode placement require separate validation.

.. autoclass:: pyhealth.tasks.PTBXLReducedLeadRhythm
    :members:
    :show-inheritance:
