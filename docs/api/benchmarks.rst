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
