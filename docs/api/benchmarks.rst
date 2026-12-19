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

Missing-History Robustness Protocol
-----------------------------------

:mod:`pyhealth.benchmarks.robustness` implements the RQ4 missing-history
protocol (:doc:`../research/rq4_trustworthy_benchmarks`): models are trained
once per patient-split seed on clean training data (fitting processors on
``train`` only) and evaluated without retraining at 0% and 10%--50% missing
patient history, with Kendall's tau-b (`Kendall, 1945
<https://doi.org/10.1093/biomet/33.3.239>`_) measuring rank stability against
the clean ranking. To run the synthetic and bundled MIMIC-III demo suites:

.. code-block:: bash

    python examples/missing_history_robustness.py \
        --output-dir leaderboard/research/rq4

.. autoclass:: pyhealth.benchmarks.MissingHistoryBenchmark
    :members:

.. autoclass:: pyhealth.benchmarks.MissingHistoryReport
    :members:

.. autofunction:: pyhealth.benchmarks.evaluate_missing_history

.. autofunction:: pyhealth.benchmarks.masked_history_batches

.. autofunction:: pyhealth.benchmarks.historical_feature_keys

.. autofunction:: pyhealth.benchmarks.kendall_tau_b

.. autofunction:: pyhealth.benchmarks.rank_stability_report

.. autofunction:: pyhealth.benchmarks.format_mask_rate_tag
