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

StageNet Attribution & Cost Benchmark (RQ2)
-------------------------------------------

:class:`~pyhealth.benchmarks.StageNetAttributionBenchmark` and its companion
helpers implement step 2 of the RQ2 interpretability protocol
(:doc:`../research/rq2_llm_interpreters`), scoring every StageNet-compatible
attribution method—including
:class:`~pyhealth.interpret.methods.LLMAgentInterpreter`—with
:func:`~pyhealth.metrics.interpretability.evaluate_attribution`
(comprehensiveness and sufficiency at 1%, 5%, 10%, 20% and 50%) on
:class:`~pyhealth.models.StageNet` for MIMIC-IV in-hospital mortality while
reporting LLM token usage and wall-clock time.

.. autoclass:: pyhealth.benchmarks.StageNetAttributionBenchmark
    :members:

.. autofunction:: pyhealth.benchmarks.build_stagenet_interpreters

.. autofunction:: pyhealth.benchmarks.evaluate_interpreter_faithfulness_and_cost

.. autofunction:: pyhealth.benchmarks.make_attribution_sample_filter

.. autofunction:: pyhealth.benchmarks.make_scripted_probing_llm

.. autofunction:: pyhealth.benchmarks.normalize_stagenet_interpreter_name

.. autofunction:: pyhealth.benchmarks.build_synthetic_stagenet_mortality_samples

.. autofunction:: pyhealth.benchmarks.split_synthetic_stagenet_mortality
