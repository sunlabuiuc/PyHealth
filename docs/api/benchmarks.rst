Benchmarks
==========

:mod:`pyhealth.benchmarks` provides the base abstractions for benchmarks. A
benchmark defines and executes evaluations. It knows nothing about runners,
storage or leaderboards.

An :class:`~pyhealth.benchmarks.Evaluation` is one unit of work, identified by
a hash of its parameters. A :class:`~pyhealth.benchmarks.Benchmark` runs a
batch of evaluations and returns one :class:`~pyhealth.benchmarks.Result` per
evaluation.

.. autoclass:: pyhealth.benchmarks.Evaluation
    :members:

.. autoclass:: pyhealth.benchmarks.Result
    :members:

.. autoclass:: pyhealth.benchmarks.Benchmark
    :members:
    :private-members: _evaluate

Label-Efficiency Protocol
-------------------------

:class:`~pyhealth.benchmarks.LabelEfficiencySplit` and
:class:`~pyhealth.benchmarks.LabelEfficiencyBenchmark` implement the RQ1
label-efficiency protocol (:doc:`../research/rq1_foundation_models`), training
models on 1%, 5%, 10%, 25% and 100% of training patients with a fixed nested
subsample per seed while keeping validation and test splits unchanged and
fitting feature processors strictly on the subsampled training patients.

.. autoclass:: pyhealth.benchmarks.LabelEfficiencySplit
    :members:

.. autoclass:: pyhealth.benchmarks.LabelEfficiencyBenchmark
    :members:

.. autofunction:: pyhealth.benchmarks.subsample_training_patients

.. autofunction:: pyhealth.benchmarks.subsample_patient_count

.. autofunction:: pyhealth.benchmarks.format_fraction_tag

Planted-Signal Attribution Benchmark
------------------------------------

RQ2 planted-signal runner (:doc:`../research/rq2_llm_interpreters`,
``examples/interpretability/planted_signal_benchmark.py``) pairing shared
``(0.7, 0.15, 0.15)`` :class:`~pyhealth.datasets.PatientSplit` ``MLP`` and
``Transformer`` (`Vaswani et al. <https://arxiv.org/abs/1706.03762>`_) models
across seeds ``(42, 1337, 2024)`` with `Input x Gradient <https://arxiv.org/abs/1605.01713>`_,
`IG <https://arxiv.org/abs/1703.01365>`_, `DeepLIFT <https://arxiv.org/abs/1704.02685>`_,
`GIM/IG-GIM <https://arxiv.org/abs/2505.17630>`_, `SHAP <https://arxiv.org/abs/1705.07874>`_,
`LIME <https://arxiv.org/abs/1602.04938>`_, and `AvgEnsemble <https://arxiv.org/abs/1903.00519>`_.

.. autoclass:: pyhealth.benchmarks.PlantedSignalBenchmark
    :members:

``InputXGradient`` is defined as a benchmark-local baseline in
:mod:`pyhealth.benchmarks` rather than :mod:`pyhealth.interpret.methods`.

.. autoclass:: pyhealth.benchmarks.InputXGradient
    :members:

.. autofunction:: pyhealth.benchmarks.build_interpreter
.. autodata:: pyhealth.benchmarks.DEFAULT_INTERPRETER_SPECS
.. autodata:: pyhealth.benchmarks.DEFAULT_MODEL_SPECS
.. autodata:: pyhealth.benchmarks.PLANTED_SIGNAL_SEEDS
.. autodata:: pyhealth.benchmarks.PLANTED_SIGNAL_KS
.. autodata:: pyhealth.benchmarks.PLANTED_SIGNAL_PERCENTAGES

Leakage checks
--------------

:mod:`pyhealth.benchmarks.leakage` checks a task for inputs recorded at or
after the prediction time, patients shared across splits and processors fitted
on non-training data. :func:`~pyhealth.benchmarks.check_task` runs all three.
To run it on every MIMIC-IV leaderboard task:

.. code-block:: bash

    python examples/leakage_checks_leaderboard.py --input-dir /path/to/data

.. autofunction:: pyhealth.benchmarks.check_task

.. autofunction:: pyhealth.benchmarks.check_future_inputs

.. autofunction:: pyhealth.benchmarks.check_patient_overlap

.. autofunction:: pyhealth.benchmarks.check_processor_fit

.. autofunction:: pyhealth.benchmarks.yaib_mimic4_predictions

.. autoclass:: pyhealth.benchmarks.Prediction

.. autoclass:: pyhealth.benchmarks.LeakageReport
    :members:

.. autoclass:: pyhealth.benchmarks.LeakageFinding
    :members:
