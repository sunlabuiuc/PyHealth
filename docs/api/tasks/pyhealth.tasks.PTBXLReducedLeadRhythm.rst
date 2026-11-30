PTB-XL reduced-lead rhythm classification
=========================================

Use this task with :doc:`../datasets/pyhealth.datasets.PTBXLDataset` and
the `PTB-XL 1.0.3 recordings on PhysioNet <https://physionet.org/content/ptb-xl/1.0.3/>`_.
When the task builds a sample, ``lead_set`` selects which channels to keep
after preprocessing. Each sample contains a 12-channel waveform, its rhythm
labels, the patient ID, the official stratification fold and a ``groups`` field
with the value ``["rhythm"]``. The task uses the 16 physician-grouped rhythm
codes. ECGs without a rhythm code are excluded for every lead set.

The full, limb-only and lead-II conditions retain the same channel positions.
Each observed lead keeps its original preprocessed values. Zeros simulate
missing information in an existing recording. Measurements from a different
device or electrode placement require separate validation.

The paired `ProtoECGNet <https://proceedings.mlr.press/v298/sethi25a.html>`_
example trains on full-lead samples. During evaluation it applies
``mask_signal`` to the same test ECGs to compare all 12 leads, the six limb
leads and lead II alone.

.. autoclass:: pyhealth.tasks.PTBXLReducedLeadRhythm
    :members:
    :show-inheritance:
