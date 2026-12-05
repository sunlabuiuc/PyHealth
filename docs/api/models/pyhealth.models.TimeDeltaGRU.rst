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
