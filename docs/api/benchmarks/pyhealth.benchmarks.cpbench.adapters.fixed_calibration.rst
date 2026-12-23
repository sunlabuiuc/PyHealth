.. _cpbench-fixed-calibration:

pyhealth.benchmarks.cpbench.adapters.fixed_calibration
======================================================

BaseConformal, LABEL, RC3P, SCRIB and NeighborhoodLabel use this adapter.
Data, task and model must share one multiclass label encoding. The native
method defines the meaning of ``alpha``, ``risk`` and other constructor
arguments. NeighborhoodLabel additionally requires a model supporting
``embed=True``; calibration embeddings can be passed through its native
``calibration_kwargs``.

Shared evaluation and cache settings are documented in
:doc:`pyhealth.benchmarks.cpbench`.

API Reference
-------------

.. autofunction:: pyhealth.benchmarks.cpbench.adapters.fixed_calibration.run
