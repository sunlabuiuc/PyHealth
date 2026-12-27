.. _cpbench-protocol:

pyhealth.benchmarks.cpbench.protocol
====================================

A *suite* is a reviewable YAML file that says what a CPBench run covers: which
registered datasets, with which task and models, which CP methods, and the shared
protocol (seeds, target miscoverage levels, split, batch size, device and metrics).
:func:`~pyhealth.benchmarks.cpbench.protocol.expand` turns it into one
:class:`~pyhealth.benchmarks.Evaluation` per dataset, model, method, alpha and seed.
The same run can be named with :ref:`command-line flags <cpbench-flags>` instead of a
file.

.. code-block:: yaml

    name: example
    seeds: [42, 43, 44, 45, 46]
    alphas: [0.01, 0.05, 0.1, 0.2]
    split:
      class: pyhealth.datasets.PatientSplit
      ratios: [0.6, 0.2, 0.2]
    batch_size: 64
    device: cuda
    metrics: [accuracy, miscoverage_overall_ps, set_size]
    methods:
      - {name: naive, class: pyhealth.calib.predictionset.BaseConformal}
      - {name: label, class: pyhealth.calib.predictionset.LABEL}
    datasets:
      - name: mimic4            # a name from the dataset registry
        profile: full           # "smoke" loads the dev subset
        task: {class: pyhealth.tasks.LengthOfStayPredictionMIMIC4}
        models:
          - name: rnn
            class: pyhealth.models.RNN
            params: {embedding_dim: 128, hidden_dim: 128}
            training: {epochs: 20}

The classification adapters take multiclass and binary tasks; FavMac takes multilabel
ones. A suite that asks for another combination records a failed run; flags reject it
before anything runs.

``split.ratios`` takes three parts (training, calibration, test) or four (training,
validation, calibration, test).

What a seed controls
--------------------

A seed controls the data split, the base model's training, and the method's own
calibration randomness. Every seed is therefore an independent repetition of the
whole pipeline, and mean and standard deviation across seeds reflect all three.

Cells and runs
--------------

Each :class:`~pyhealth.benchmarks.cpbench.protocol.Run` carries its Evaluation, its
``cell`` (dataset, profile, task, model, method and alpha) and its seed. Runs that
differ only in seed share a cell, which is the unit that results are aggregated over.

Generic method wiring
---------------------

Classes are named by dotted import path. A method receives ``alpha`` only if its
constructor accepts it, and ``random_state`` only if it accepts that and the suite
did not fix it, so a method added to PyHealth runs on every compatible dataset
without any change here. A method with no ``alpha`` runs once per seed. Parameters
a method does not accept raise instead of being ignored.

.. _cpbench-flags:

Running from flags
------------------

``run``, ``check`` and ``report`` take either ``--suite`` or four flags that name what
to run:

.. code-block:: console

    python -m pyhealth.benchmarks.cpbench run \
        --dataset mimic4 --data /path/to/mimiciv \
        --task LengthOfStayPredictionMIMIC4 --model RNN \
        --method LABEL aps --alpha 0.1 0.05 --seed 0 1 2 \
        --cache cache/ --out runs/

``--dataset`` is a registered dataset (``list-datasets``) or any
:mod:`pyhealth.datasets` class, ``--task`` and ``--model`` are any PyHealth task and
model classes, and ``--method`` is any method CPBench has an adapter for, or a score
name of ``BaseConformal`` (``aps``, ``raps``, ...). ``list-methods`` shows them with
the task modes each takes. Several models, methods, alphas and seeds run every
combination.

.. list-table::
    :header-rows: 1
    :widths: 35 65

    * - Flag
      - Meaning
    * - ``--alpha``, ``--seed``
      - Miscoverage levels (default 0.1) and seeds (default 0).
    * - ``--ratios``, ``--splitter``, ``--split-arg``
      - Split ratios (default 0.6 0.2 0.2), or another split class and its arguments.
    * - ``--epochs``, ``--batch-size``, ``--device``, ``--train-arg``
      - Training of the base model.
    * - ``--metrics``
      - Metrics to report; each task mode has a default set.
    * - ``--risk``
      - ``SCRIB``: target risk (required). Several values run several variants.
    * - ``--target-label-dist``
      - ``LabelShift`` (required): ``bbse`` or ``oracle`` to estimate the target label
        distribution, or one value per class.
    * - ``--weights``
      - ``CovariateLabel``: ``kde`` (default), ``kmm``, ``logistic`` or ``forest`` weights.
    * - ``--group-key``
      - ``GroupConditionalConformal``: the sample field that defines the groups.
    * - ``--model-arg``, ``--method-arg``, ``--method-option``, ``--task-arg``, ``--dataset-arg``
      - Any other setting as ``KEY=VALUE``, or ``NAME.KEY=VALUE`` for one model or method.
    * - ``--profile smoke``
      - The small development subset of the dataset.

A choice that cannot work stops the command with a message before anything is trained:
an unknown name, a missing or misplaced flag, or a method that does not take the
task's mode. ``run`` then builds the data and each model once and tries one batch, so
that a model that cannot read the task, missing embeddings or a missing group field
also stop it first (``--no-preflight`` skips this). ``--save-suite PATH`` writes the
flags as a suite file.

Command line
------------

.. code-block:: console

    python -m pyhealth.benchmarks.cpbench list-datasets
    python -m pyhealth.benchmarks.cpbench list-methods
    python -m pyhealth.benchmarks.cpbench check  --suite smoke --roots roots.yaml
    python -m pyhealth.benchmarks.cpbench run    --suite suite.yaml --out runs/ --cache cache/ --shard 0/8
    python -m pyhealth.benchmarks.cpbench report --suite suite.yaml --out runs/ --also other_runs/ --strict
    python -m pyhealth.benchmarks.cpbench compat --suite suite.yaml --out compat/ --cache cache/

``--suite`` takes the path of a suite file or the name of a packaged suite. Data roots
come from ``--data`` (a suite with one dataset), ``--roots`` (a YAML mapping dataset
names to paths) or the ``CPBENCH_ROOT_<NAME>`` and ``CPBENCH_DATA_ROOTS`` variables.
The cache comes from ``--cache`` or ``CPBENCH_CACHE_DIR``. ``run`` refuses to start
without a cache directory, because every run would otherwise rebuild its dataset and
model, which takes hours on large datasets.

``check`` shows whether each dataset root resolves and how many runs are asked for.
``run`` exits with status 1 if any run failed (``--show-errors`` prints why; the
messages may quote the data), and ``report`` with status 2 under ``--strict`` if any
cell is incomplete or ran on mixed hardware, or the records differ in versions. To spread a campaign over GPUs or servers,
start one ``run`` per shard, each with its own ``CUDA_VISIBLE_DEVICES``, and
``report`` over the directories they wrote.

The evaluations a suite expands to are run by CPBench, so a method needs a CPBench
adapter to run; any other combination is recorded as a failed run with its error type.

Running a suite
---------------

:func:`~pyhealth.benchmarks.cpbench.protocol.run_suite` runs a list of runs and writes one
JSON record per run, atomically, named by the run's portable id. That makes a long
campaign safe to interrupt and easy to spread over machines:

* **Resume.** A run whose record already says ``success`` is skipped, so a killed job
  restarts where it stopped. Failed runs are retried only with ``retry_failed=True``.
* **Sharding.** ``shard=(i, n)`` runs the runs whose portable id falls in shard ``i`` of
  ``n``. Independent processes, on different GPUs or servers, cover the grid together
  and disjointly, with no coordination.
* **Pooling.** Records match their runs by portable id, so
  :func:`~pyhealth.benchmarks.cpbench.protocol.load_results` combines directories
  written on different machines, and a success in any of them beats a failure.

Each record stores the GPU class the run used. :func:`~pyhealth.benchmarks.cpbench.protocol.write_report`
aggregates the pooled records into ``summary.json``, ``summary.csv`` and
``manifest.json``, and marks any cell whose seeds ran on more than one GPU class
(``mixed_hardware``), since hardware can move numbers the seeds are meant to explain.

A record's ``private`` section holds the raw error text, which may contain patient
data. It never appears in a report, and record files must not be published.

Aggregating across seeds
------------------------

:func:`~pyhealth.benchmarks.cpbench.protocol.aggregate` returns one row per cell
with the mean, the half-width of its 95% t-interval (``ci95``), the sample standard deviation (``ddof=1``; NaN for a single run), the
minimum and the maximum of every metric. Nothing is dropped silently:

* failed runs are counted and listed by seed and error type, and a cell with any
  failed or missing run has ``complete=False``;
* a NaN metric value, such as a rate that is undefined on a run, is counted in
  ``n_nan`` and left out of the mean, and a metric that is NaN everywhere stays NaN;
* array metrics are summarised elementwise, and incompatible shapes or non-numeric
  values are flagged with an ``error`` entry.

Error messages are never copied into the rows, the CSV or the JSON: a result's
``error`` text may contain patient data and must not be published, so only
``error_type`` is kept.

Judging coverage
----------------

For cells with a target ``alpha`` that report ``miscoverage_overall_ps`` and whose results
record their split sizes (``n_calibration`` and ``n_test``), each row also has
``coverage``, the split conformal ``reference_coverage`` and ``reference_sd`` for the
runs' calibration and test sizes, ``coverage_tolerance`` and ``meets_target``. The
tolerance is two reference standard errors over the seeds, fixed before looking at
results. For confidence intervals on one run's coverage, resample whole patients.

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.validity.coverage_reference

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.validity.patient_bootstrap_interval

Manifests
---------

:func:`~pyhealth.benchmarks.cpbench.protocol.build_manifest` records what produced a
set of results: the suite and its hash, the PyHealth release, its commit (none for a
pip install) and whether the checkout was modified, the Python, torch and numpy versions, the hardware (GPU classes, CUDA
version, CPU count), the dataset roots with the sizes of their marker files, and every
run's evaluation id, portable id, cell, seed and status.

Evaluation ids contain the dataset root, so the same experiment has different ids on
different machines. The *portable id* leaves out the root, cache directory and worker
count: the same experiment has the same portable id wherever the data is mounted.

Code launched from a copy without a ``.git`` directory can pass its commit in the
``CPBENCH_COMMIT`` (and ``CPBENCH_DIRTY``, ``0`` or ``1``) environment variables.

Results should only be pooled when they come from the same code, library versions and
suite. Each run record stores its code and library versions, and ``report`` does not
refuse records that differ: it marks a cell whose seeds differ (``mixed_code``), lists
every version under ``record_versions`` in the manifest, warns when there is more than
one, and exits with status 2 under ``--strict``. To compare two whole manifests,
:func:`~pyhealth.benchmarks.cpbench.protocol.require_comparable` raises
:class:`~pyhealth.benchmarks.cpbench.protocol.ManifestMismatch` otherwise. Different GPU
classes do not block pooling, but they stay recorded in each manifest.

Compatibility matrix
--------------------

PyHealth has no checks between datasets, tasks, models and CP methods, and a hand-kept
compatibility table would rot. :func:`~pyhealth.benchmarks.cpbench.protocol.compat.run_compat`
finds out by running: a *canary suite* (the suite with its first seed, one alpha and every
dataset on its small dev profile) runs each dataset, task, model and method combination once.
Each is recorded as a success or a failure with its error type, and
:func:`~pyhealth.benchmarks.cpbench.protocol.compat.format_matrix` tabulates them. Only the methods
the suite lists are run: a new method joins the matrix once the suite names it and CPBench
has an adapter for it. A failure is a finding, not a
verdict: it can mean an incompatible combination or a bug. The error type is shown; the
message may contain patient data and is not.

Validation
----------

Unknown keys, duplicate keys, empty or duplicate seeds, alphas outside (0, 1),
ratios that do not sum to one, unknown profiles, malformed import paths and a
dataset that names an undeclared method all raise when the suite loads.

API Reference
-------------

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.load_suite

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.parse_suite

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.expand

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.resolve

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.aggregate

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.flatten

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.write_csv

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.write_json

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.build_manifest

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.write_manifest

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.portable_id

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.compare_manifests

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.require_comparable

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.suite_hash

.. autoexception:: pyhealth.benchmarks.cpbench.protocol.ManifestMismatch

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.run_suite

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.load_results

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.load_records

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.write_report

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.parse_shard

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.shard_of

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.compat.run_compat

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.compat.canary_suite

.. autofunction:: pyhealth.benchmarks.cpbench.protocol.compat.format_matrix

.. autofunction:: pyhealth.benchmarks.cpbench.flags.suite_from_flags

.. autofunction:: pyhealth.benchmarks.cpbench.flags.add_selection_flags

.. autofunction:: pyhealth.benchmarks.cpbench.flags.given_flags

.. autofunction:: pyhealth.benchmarks.cpbench.flags.method_catalogue

.. autofunction:: pyhealth.benchmarks.cpbench.flags.preflight

.. autofunction:: pyhealth.benchmarks.cpbench.flags.task_kind

.. autoclass:: pyhealth.benchmarks.cpbench.flags.Selection

.. autofunction:: pyhealth.benchmarks.cpbench.adapters.supported_kinds

.. autoclass:: pyhealth.benchmarks.cpbench.protocol.SuiteSpec
    :members:
    :undoc-members:

.. autoclass:: pyhealth.benchmarks.cpbench.protocol.Run
    :members:
    :undoc-members:
