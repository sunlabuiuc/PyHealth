Benchmarks
==========

:mod:`pyhealth.benchmarks` provides the base abstractions for benchmarks. A
benchmark defines and executes evaluations. It knows nothing about runners,
storage or leaderboards.

An :class:`~pyhealth.benchmarks.Evaluation` is one unit of work, identified by
a hash of its parameters. A :class:`~pyhealth.benchmarks.Benchmark` runs a
batch of evaluations and returns one :class:`~pyhealth.benchmarks.Result` per
evaluation.

:class:`~pyhealth.benchmarks.ModelBenchmark` trains and evaluates PyHealth
models across split seeds from task configuration mappings, including
:class:`~pyhealth.autoimprove.AutoImprover` arms built with
:func:`~pyhealth.benchmarks.autoimprove_model_entry`. For standard PyTorch
arms, each seed entry under ``result.metadata["seeds"][str(seed)]`` contains
``{"metrics"}`` (including ``"loss"`` from :meth:`~pyhealth.trainer.Trainer.evaluate`);
for ``AutoImprover`` arms, each seed entry contains
``{"metrics", "selected_config"}`` (scoring prediction-based task metrics while
omitting batch training ``"loss"`` and rejecting model-state metrics such as
``"ddi"``), and only ``training.metrics`` and ``trainer.monitor`` are read from
the task's ``training`` block because ``AutoImprover`` draws its own
``train_params`` from its ``RunConfig`` and ``SearchSpace``.

.. autoclass:: pyhealth.benchmarks.Evaluation
    :members:

.. autoclass:: pyhealth.benchmarks.Result
    :members:

.. autoclass:: pyhealth.benchmarks.Benchmark
    :members:
    :private-members: _evaluate

.. autoclass:: pyhealth.benchmarks.ModelBenchmark
    :members:

.. autofunction:: pyhealth.benchmarks.autoimprove_model_entry

.. autofunction:: pyhealth.benchmarks.is_autoimprove_target

.. autofunction:: pyhealth.benchmarks.run_autoimprove_seed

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
