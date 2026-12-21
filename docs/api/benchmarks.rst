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
:func:`~pyhealth.benchmarks.autoimprove_model_entry`. In mixed tasks, keep
``training.metrics`` on the task for standard models. To use mode defaults
for AutoImprover alone, set ``training: {metrics: null}`` on its model entry.
AutoImprover drops ``"loss"`` and rejects empty, loss-only or ``"ddi"`` lists.

The reported score includes features awaiting review. Each seed's
``selected_config.test_summary.held_back`` lists their names.

:class:`~pyhealth.benchmarks.ModelBenchmark` supports these arms directly.
``LabelEfficiencyBenchmark`` currently supports standard model arms only.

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

CPBench
-------

**CPBench** (experimental) evaluates the prediction set constructors from
:doc:`calib` on PyHealth datasets, tasks and models. Each evaluation names the
dataset, task, model, method, metrics and protocol. CPBench trains the model,
calibrates the method and scores its prediction sets on the test split. With a
cache directory, evaluations that differ only in method or metrics reuse one
trained model instead of retraining it. An evaluation that fails while running
is returned as a failed Result instead of stopping the batch. Supported
methods:

- :class:`~pyhealth.calib.predictionset.BaseConformal`: Standard split conformal prediction
- :class:`~pyhealth.calib.predictionset.LABEL`: Conformal prediction with bounded error
- :class:`~pyhealth.calib.predictionset.SCRIB`: Class-specific risk control
- :class:`~pyhealth.calib.predictionset.FavMac`: Value-maximizing sets with cost control
- :class:`~pyhealth.calib.predictionset.LabelShift`: Label shift adaptive conformal prediction
- :class:`~pyhealth.calib.predictionset.RC3P`: Rank-calibrated class-conditional conformal prediction
- :class:`~pyhealth.calib.predictionset.NeighborhoodLabel`: Neighborhood Conformal Prediction (NCP)

Getting Started
~~~~~~~~~~~~~~~

New to CPBench? Check out this complete example:

**Browse all examples online**: https://github.com/sunlabuiuc/PyHealth/tree/master/examples

- **Example**: ``examples/cpbench/synthetic.py`` - Conformal prediction methods compared on synthetic data, demonstrating:

  - Describing one evaluation per method, with the same model and split settings
  - Comparing BaseConformal, LABEL, RC3P, SCRIB, NeighborhoodLabel and FavMac
  - Reading each method's status and metrics, such as coverage and set size, from its Result

Run it from the repository root with:

.. code-block:: console

    python -m examples.cpbench.synthetic

Module Contents
~~~~~~~~~~~~~~~

.. toctree::
    :maxdepth: 3

    benchmarks/pyhealth.benchmarks.cpbench
