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

RQ1 Main Table and Figure
-------------------------

:func:`~pyhealth.benchmarks.build_arm_report` turns saved
:class:`~pyhealth.benchmarks.ModelBenchmark` and
:class:`~pyhealth.benchmarks.LabelEfficiencyBenchmark` results into the main
table and figure of :doc:`../research/rq1_foundation_models`:

.. code-block:: console

    python examples/rq1_report.py --results output/rq1 --output output/report

``examples/rq1_arms.yaml`` says which arm each model belongs to (``--arms`` takes
another file), and ``examples/rq1_eicu_demo.py`` makes a first results folder from
the open eICU demo.

**Input.** ``<results>/<dataset>/<task>/<model>/result.json``, so give
``ModelBenchmark`` the output folder ``<results>/<dataset>``. The label-efficiency
folders ``<task>/fraction_<tag>/<model>/`` go next to them. List ``roc_auc``,
``pr_auc`` and ``ECE`` in the task's ``training.metrics``; results without an AUROC
aren't used.

**Paired tests need predictions.** Set ``"save_predictions": True`` in the
benchmark's ``env`` (at the top level of ``env.yaml``). Models trained from then
on save each seed's validation and test predictions next to the checkpoints (an
AutoImprover arm only those of the test part). The labels must be 0 or 1, for each
sample or, as in the YAIB AKI and sepsis tasks, for each hour. A finished run is
reused as it is: to add seeds or get its predictions, train it again with another
``version``. All models of a task must have their predictions in one results
folder. If you collect them there, copy whole model folders, also the empty ones
that failed runs leave.

The report compares the arms on them and writes ``comparisons.json`` next to the
model folders. This can take minutes, or much longer with a label per hour, so the
file is reused until something changes or you ask for more resamples. An outdated
file is never used, and only replaced where all that it was made from is. To leave
out a failed model, delete its folder and this file.

**Sharing results.** The ``seed<N>/`` folders hold patient ids and predictions, so
keep results in a folder that git ignores, such as ``output/``.
``comparisons.json`` holds neither, but model ids, results, intervals, the numbers
of test patients and a checksum. A number of patients from 1 to 10, or one that
would reveal it, is left out, but exact scores of a very small test part can still
hint at it. Run the report, then copy only the aggregate files, and all of a task
at once. Its folder shouldn't exist there yet, so that no older model or file is
mixed in:

.. code-block:: console

    mkdir -p leaderboard/research/rq1/<dataset>
    rsync -amL --include='*/' --include=result.json --include=comparisons.json \
        --exclude='*' output/rq1/<dataset>/<task> leaderboard/research/rq1/<dataset>/

**How a winner is marked**

- Each arm is represented by its model with the best validation AUROC over the
  seeds its models share, also for AUPRC. With several models but no usable
  validation predictions for the same seeds and samples, the best test AUROC
  decides, and the arm can't be marked as winner. So an arm with an AutoImprover
  model can only win if it has no other model. A model with fewer than 3 seeds is
  only chosen if no model of its arm has 3.
- An arm is "not tested" while it isn't clear which of its models is the best: if
  they have different test samples or share fewer than 3 seeds, or if one has no
  usable ``result.json``, fewer than 3 seeds or no test predictions that match it.
- One arm beats another on AUROC or AUPRC if the 95% bootstrap interval of the
  paired difference excludes 0 on the same side in every seed, with at least 3
  seeds, the same for both, and, in each test part, at least 20 patients with and
  20 without the outcome (a patient with samples of both kinds counts as both).
  Whole patients are resampled. This is stricter than a test of the mean over the
  seeds, so it misses more of the small differences.
- The winning arm on a metric must beat both other arms.
- ECE has no interval, because bootstrap intervals of ECE are biased.

.. autofunction:: pyhealth.benchmarks.build_arm_report

.. autofunction:: pyhealth.benchmarks.load_arms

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

Pediatric Appendicitis Clinical-Score Benchmark
-----------------------------------------------

:class:`~pyhealth.benchmarks.PediatricAppendicitisBenchmark` implements the RQ6
pediatric appendicitis protocol (:doc:`../research/rq6_clinical_scores`,
``examples/clinical_scores/pediatric_appendicitis_benchmark.py``) on
:class:`~pyhealth.datasets.RegensburgPediatricAppendicitisDataset` (`UCI 938
<https://archive.ics.uci.edu/dataset/938/regensburg+pediatric+appendicitis>`_,
`Zenodo 10.5281/zenodo.7711412 <https://doi.org/10.5281/zenodo.7711412>`_),
comparing clinician-recorded and rule-computed `Alvarado (1986)
<https://doi.org/10.1016/S0196-0644(86)80993-3>`_ and `Pediatric Appendicitis
Score (Samuel, 2002) <https://doi.org/10.1053/jpsu.2002.32893>`_ models against
logistic regression, histogram gradient boosting, MLP and multi-view ultrasound
fusion across shared ``(0.7, 0.1, 0.2)`` :class:`~pyhealth.datasets.PatientSplit`
seeds ``(42, 1337, 2024)``.

.. autoclass:: pyhealth.benchmarks.PediatricAppendicitisBenchmark
    :members:

.. autoclass:: pyhealth.benchmarks.AlvaradoScoreModel
    :members:

.. autoclass:: pyhealth.benchmarks.PediatricAppendicitisScoreModel
    :members:

.. autoclass:: pyhealth.benchmarks.TabularHistGBM
    :members:

.. autoclass:: pyhealth.benchmarks.TabularUltrasoundFusion
    :members:

.. autofunction:: pyhealth.benchmarks.compute_alvarado_score

.. autofunction:: pyhealth.benchmarks.compute_pas_score

.. autofunction:: pyhealth.benchmarks.pediatric_appendicitis.cutoff_operating_metrics

.. autofunction:: pyhealth.benchmarks.pediatric_appendicitis.compare_appendicitis_models

.. autofunction:: pyhealth.benchmarks.pediatric_appendicitis.evaluate_appendicitis_predictions

.. autodata:: pyhealth.benchmarks.DEFAULT_APPENDICITIS_MODELS
.. autodata:: pyhealth.benchmarks.APPENDICITIS_BENCHMARK_SEEDS

Paper ports against their papers
--------------------------------

The main table and figure of :doc:`../research/rq5_port_reproducibility`, built
from saved ``result.json`` files:

.. code-block:: bash

    python examples/rq5_report.py --results leaderboard/research/rq5

.. autofunction:: pyhealth.benchmarks.load_port_results

.. autofunction:: pyhealth.benchmarks.format_port_report

.. autofunction:: pyhealth.benchmarks.plot_port_report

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
the clean ranking. Historical fields are detected by processor class (override
with ``feature_keys`` or ``task.missing_history_fields`` when a static token
list uses ``SequenceProcessor`` or sequential inputs use ``TensorProcessor``).
:class:`~pyhealth.benchmarks.MissingHistoryBenchmark` defaults to
``save_artifacts=True`` in Python, whereas the CLI leaves per-seed artifacts
off by default so leaderboard runs emit only aggregate JSONs unless
``--save-artifacts`` is passed. To run the synthetic and bundled MIMIC-III
demo suites:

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

RQ7 Translation Analysis
------------------------

The main table and figure of :doc:`../research/rq7_clinical_tasks`: do model
rankings on the existing benchmark tasks carry over to newer clinical tasks?
One command builds them from saved ``result.json`` files:

.. code-block:: console

    python examples/clinical_tasks/rq7_report.py --results leaderboard/research/rq7 --output rq7_report

It reads ``<results>/<dataset>/<task>/<model>/result.json`` and writes

- ``rq7_table.md`` and ``rq7_table.csv``: AUROC, AUPRC, calibration (ECE and
  calibration slope) and sensitivity at fixed alert rates per model family and
  task, with 95% bootstrap intervals;
- ``rq7_tau.csv``: Kendall's tau-b between the families' ranking on the existing
  tasks and on each new task, with its interval, and the ranks;
- ``rq7_ranks.png``: each family's rank on the existing tasks against its rank on
  each new task.

``examples/clinical_tasks/rq7_report.yaml`` says which tasks are existing or
new, and which models form a family. Its task and model ids are placeholders
until the RQ7 benchmark suite exists. With ``--synthetic`` instead of
``--results``, the command reports on simulated results, marked as such.

A plain :class:`~pyhealth.benchmarks.ModelBenchmark` result has only metric
values. For the intervals and the alert rates, run the models with
:class:`~pyhealth.benchmarks.TranslationBenchmark`, which takes the same configs
and adds aggregates to each seed's entry, never patient ids or predictions:

.. code-block:: python

    from pyhealth.benchmarks import TranslationBenchmark

    env = {"paths": {"output_dir": "leaderboard/research/rq7/mimic4"}}
    TranslationBenchmark(env, tasks).run()

If the folder already holds plain ``ModelBenchmark`` results of the same model
versions, those of binary tasks are run again to add the aggregates. A run
folder is replaced, with its checkpoints, once its new run succeeds; if that
fails, the plain result stays.

The samples need a ``patient_id``, since whole patients are resampled. Without
it, the entry is null and the report shows the plain metrics without intervals.

Each entry's ``cohort`` digest, which shows whether two models were tested on
the same patients, is an unkeyed hash of the test patients' ids and labels. It
does not list them, but whoever has a list of ids and labels can check whether
it is that test set.

A run folder also holds each seed's checkpoints, processors and patient split;
share only the ``result.json`` files.

.. automodule:: pyhealth.benchmarks.translation_report
    :no-members:

.. autoclass:: pyhealth.benchmarks.TranslationBenchmark
    :members:

.. autofunction:: pyhealth.benchmarks.translation_details

.. autofunction:: pyhealth.benchmarks.load_results

.. autofunction:: pyhealth.benchmarks.load_report_config

.. autofunction:: pyhealth.benchmarks.build_translation_report

.. autoclass:: pyhealth.benchmarks.TranslationReport
    :members:

.. autofunction:: pyhealth.benchmarks.plot_translation_report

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
- :class:`~pyhealth.calib.predictionset.CovariateLabel`: Covariate shift adaptive conformal prediction
- :class:`~pyhealth.calib.predictionset.LabelShift`: Label shift adaptive conformal prediction
- :class:`~pyhealth.calib.predictionset.RC3P`: Rank-calibrated class-conditional conformal prediction
- :class:`~pyhealth.calib.predictionset.ClusterLabel`: K-means cluster-based conformal prediction
- :class:`~pyhealth.calib.predictionset.NeighborhoodLabel`: Neighborhood Conformal Prediction (NCP)
- :class:`~pyhealth.calib.predictionset.GroupConditionalConformal`: Group-conditional conformal prediction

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
