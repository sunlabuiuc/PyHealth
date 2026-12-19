pyhealth.models.TimeDeltaGRU
============================

Overview
--------

Time-delta concatenation GRU baseline (Stage 2 of ``BTY-73``), independently
implemented from:

    Sebastiano Barbieri, James Kemp, Oscar Perez-Concha, Sradha Kotwal,
    Martin Gallagher, Angus Ritchie, and Louisa Jorm.
    "Benchmarking Deep Learning Architectures for Predicting Readmission to
    the ICU and Describing Patients-at-Risk."
    *Scientific Reports* 10, 1111 (2020).
    https://www.nature.com/articles/s41598-020-58053-z

Time input convention
---------------------

This model takes chronologically ordered event timestamps measured from a
common reference. The default ``time_mode="elapsed_before_end"`` takes
decreasing offsets to an endpoint, such as the hours remaining until ICU
discharge. The ``"elapsed_since_start"`` mode takes increasing timestamps.

Although StageNet features often carry precomputed inter-event gaps,
``StageNetProcessor`` passes those numbers through without changing their
meaning. To reuse such a feature here, take the cumulative sum of the gaps
before creating the dataset, then select ``time_mode="elapsed_since_start"``.
For example, ``[0, 2, 1.3]`` becomes ``[0, 2, 3.3]``. Do not include
events recorded after the prediction cutoff; the model sees the full
supplied sequence.

Unlike ``RNN_V2`` with its GRU time feature, this baseline consumes
the StageNet feature schema and supplies reverse-direction gaps to a
separate backward GRU when bidirectional encoding is enabled.

API Reference
-------------

.. autoclass:: pyhealth.models.time_delta_gru.TimeDeltaGRU
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.time_delta_gru.TimeDeltaGRULayer
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.models.time_delta_gru.elapsed_time_to_delta
