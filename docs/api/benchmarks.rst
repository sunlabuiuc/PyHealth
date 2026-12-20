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

Clinical scores
---------------

Published bedside scores run in :class:`~pyhealth.benchmarks.ModelBenchmark`
as rule-based models (:doc:`../research/rq6_clinical_scores`), on the same
splits, seeds and metrics as learned models. They have nothing to train, so
give them ``epochs: 0``:

.. code-block:: yaml

    models:
      - id: alvarado
        name: Alvarado score
        version: <commit SHA>
        target: pyhealth.benchmarks.AlvaradoScore
        params:
          feature_keys: {wbc_count: WBC_Count}
        training: {epochs: 0}

.. autoclass:: pyhealth.benchmarks.AlvaradoScore
    :members:

.. autoclass:: pyhealth.benchmarks.PediatricAppendicitisScore
    :members:

.. autoclass:: pyhealth.benchmarks.ClinicalScore
    :members:

.. autoclass:: pyhealth.benchmarks.ScoreItem
    :members:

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
