pyhealth.tasks.intraoperative_hypotension
=========================================

Overview
--------

Predicts from a short waveform window whether hypotension (mean arterial
pressure below 65 mmHg for at least one minute) starts within the next five
minutes of an operation. Use it with :class:`pyhealth.datasets.VitalDBDataset`.

Windows are sampled at a fixed stride and are never selected by their outcome,
which avoids the selection bias described by `Enevoldsen and Vistisen (2022)
<https://doi.org/10.1097/ALN.0000000000004320>`_. Each sample also carries the
current mean arterial pressure, so that a model can be compared with the
baseline of predicting from that value alone.

API Reference
-------------

.. automodule:: pyhealth.tasks.intraoperative_hypotension
    :members:
    :undoc-members:
    :show-inheritance:
