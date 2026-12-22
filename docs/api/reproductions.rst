Reproductions
=============

Use :mod:`pyhealth.reproductions` to compare one published experiment with
a PyHealth implementation and a simple baseline. The runner uses
:doc:`benchmarks` to evaluate both roles on the same patient partitions.
See :doc:`../research/rq5_port_reproducibility` for the research question.

Validate an experiment
----------------------

Use one YAML file per cited experiment. Group metrics only when they share
the same cohort, task, split and fitted checkpoint. Only validate trusted
files because resolving a model imports its Python module.

From a PyHealth checkout, validate the bundled
:download:`example.yaml <../../leaderboard/research/rq5/example.yaml>`.
Its citation and scores are fictional. No data download is required.

.. literalinclude:: ../../leaderboard/research/rq5/example.yaml
   :language: yaml

.. code-block:: bash

   python -m pyhealth.reproductions leaderboard/research/rq5/example.yaml --validate-only

To inspect the same plan in Python, run the following from the checkout root.

.. code-block:: python

   from pathlib import Path
   from pyhealth.reproductions import Reproduction, load_experiment

   example = Path("leaderboard/research/rq5/example.yaml")
   run = Reproduction(load_experiment(example))
   print(run.plan())

The validator resolves the targets, inspects a single binary, multiclass,
multilabel, regression, time-series binary or time-series regression output and
calls the registered scorer on synthetic inputs. Both roles
share the metric names in paper order. Probe scores are discarded.

``--validate-only`` prints the resolved plan without loading the cohort, building
models, training or creating a run directory. It cannot establish model input
compatibility or the availability of both classes in a real split. Metrics
requiring model-specific context, such as the drug interaction matrix for
``ddi``, are unsupported.

An invalid configuration or unsupported output returns a nonzero exit status.

YAML fields
-----------

All four sections are required. Use unique keys and nonblank text.

.. list-table::
   :header-rows: 1
   :widths: 35 65

   * - Field
     - Meaning
   * - ``paper.title``, ``paper.citation``
     - Published title and full reference, including a DOI or stable URL when available.
   * - ``paper.locator``
     - Optional table, row or figure identifying the claim.
   * - ``paper.dataset``, ``paper.task``
     - Descriptions from the paper.
   * - ``paper.metrics``
     - Nonempty list of mappings, each with a unique PyHealth ``name`` and finite numeric ``reported_value`` on the scorer’s scale.
   * - ``controls.dataset``, ``controls.task``
     - Public class names exported by ``pyhealth.datasets`` and ``pyhealth.tasks``. Use a name or a mapping with ``name`` and ``params``.
   * - ``controls.split.strategy``
     - Required. Only ``patient`` is supported.
   * - ``controls.split.ratios``
     - Exactly three finite positive fractions in train, validation, test order. Their sum must be within 0.000001 of 1.
   * - ``controls.deviations``
     - Optional list of nonblank descriptions of differences from the paper. An empty or omitted list means no deviations were recorded.
   * - ``controls.seeds``
     - Nonempty list of distinct integers from 0 through 4294967295.
   * - ``reproduction.model``
     - Fully qualified public class path to a PyHealth BaseModel subclass.
   * - ``baseline.model``
     - ``logistic_regression`` for LogisticRegression or ``gru`` for RNN with ``rnn_type`` set to ``GRU``.

Set constructor arguments directly using ``params``. For example, use
``dataset: {name: MIMIC3Dataset, params: {tables: [DIAGNOSES_ICD]}}`` in controls,
or add ``params: {hidden_dim: 64}`` alongside the RNN model. Both model roles
accept optional parameters. Use only public scalar values or lists of scalars.

Parameters appear in reports. The same rules apply to strings in lists
and to optimizer parameters. Public labels such as ``ICD9/CM`` and public
URIs such as ``https://example.org/codes`` are accepted. The validator rejects
local path prefixes such as ``/``, ``~/``, ``./``, ``../``, Windows drive letters
and ``file:`` URIs. A relative path like ``data/events`` can look like a label.
Keep local paths, credentials, signed URLs and patient information out of
the YAML.

The runner supplies the dataset root, device, seeds and split.
Use ``controls.training`` for shared training settings. An RNN port can set ``params: {rnn_type: GRU}``
under ``reproduction``. Baseline shortcuts reserve ``rnn_type`` so that ``gru``
always constructs a GRU.

The validator rejects scalar splits, missing ratios and unknown fields. If a
study specifies official folds, wait for a compatible split strategy instead
of substituting random patient partitions.

Check the citation, cohort, metric definition and scale manually. For instance,
binary ``pr_auc`` uses average precision. A paper reporting a percentage must be
converted to the corresponding fraction for a scorer returning fractions.

Run a comparison
----------------

From a Git checkout with PyHealth installed in editable mode, supply a trusted
experiment, a prepared local dataset root and a private directory for runs.
The example above is for validation only. For training, the dataset must accept
``root``, ``dev`` and ``cache_dir`` alongside any supplied parameters. Both models
must accept the same task samples and support construction with ``dataset=train``
and the indicated baseline parameters.

.. code-block:: bash

   python -m pyhealth.reproductions "$EXPERIMENT" \
     --data-root "$DATA_ROOT" --output-dir "$OUTPUT_DIR" --device cpu

``--data-root`` defaults to ``PYHEALTH_DATA_ROOT``. The output parent defaults to
``~/.pyhealth/rq5/runs``. Relative paths start at the caller's working directory.
Each invocation creates and prints a unique private run directory. Keep the
entire directory private, including caches, patient splits, logs, processors
and checkpoints. Keep it outside the checkout. The default device is CPU.
CUDA and MPS are optional.

Both roles train once per seed for all requested metrics. The default protocol
uses 10 epochs, batches of 64, AdamW with learning rate 0.001, weight decay 0
and maximum gradient norm 5. Trainer restores the checkpoint with the lowest
validation loss before test scoring. The reproduction runner requires
a saved best checkpoint before scoring.

Use the CLI to record a portable command and optionally export the report.
In Python, ``load_experiment`` checks the YAML structure and ``Reproduction``
runs preflight. Call ``plan()`` to inspect the settings before training.

.. code-block:: python

   experiment = Reproduction(load_experiment(Path("experiment.yaml")))
   print(experiment.plan())
   report = experiment.run(
       data_root=Path("/data/cohort"),
       output_dir=Path.home() / "private-runs",
       on_start=print,
   )
   print(report["summary"])

Configure training
------------------

Both roles start from the default protocol above. ``controls.training``
changes it for both roles, and ``controls_override.training`` under
``reproduction`` or ``baseline`` changes it for one role. Each level applies only
the fields it states. Merge the following example into an existing experiment.

.. code-block:: yaml

   paper:
     training:
       epochs: 50
       comment: "Section 4.2 reports 50 epochs and omits the batch size."
   controls:
     training:
       epochs: 50
       batch_size: 64
       trainer:
         weight_decay: 0.01
   baseline:
     model: logistic_regression
     controls_override:
       training:
         optimizer:
           params: {lr: 0.0005}

- ``paper.training`` records only what the source reports, so it never changes
  a training plan. Structured values cannot contain slashes or backslashes.
  Use ``comment`` for free text and ``controls.deviations`` for known departures.
  Review both for private information before exporting.
- ``epochs`` and ``batch_size`` must be positive integers.
- ``optimizer.target`` is a fully qualified ``torch.optim.Optimizer`` subclass and
  ``optimizer.params`` holds its constructor options. Omit ``target`` to inherit
  the current optimizer (AdamW by default). The runner matches target paths
  exactly, including on replay. Changing the path resets inherited parameters
  even if both paths refer to the same class. Supply a positive finite learning
  rate when changing paths. Write ``0.001`` or ``1.0e-3`` because the YAML loader
  reads ``1e-3`` as text. Optimizers that require a closure, such as ``LBFGS``,
  are rejected.
- Set ``trainer.weight_decay`` to a nonnegative number. Trainer applies zero
  decay to biases and LayerNorm weights. It sets decay on both parameter
  groups, so the runner rejects ``optimizer.params.weight_decay``. Positive
  decay requires an optimizer with a ``weight_decay`` constructor parameter.
- ``trainer.max_grad_norm`` is the clipping norm. Omit it to inherit the shared
  norm, give a positive number or set ``null`` to disable clipping.
- ``trainer.monitor`` and ``trainer.monitor_criterion`` select the checkpoint and
  stay shared by both roles. The default is validation ``loss`` with ``min``. Any
  other monitor is a scorer key for the task with a known better direction,
  such as ``roc_auc`` with ``max``. Metrics compared by distance from a target,
  such as ``oe_ratio``, cannot be monitors. A monitor that is not a paper
  metric is computed on validation samples only. Held-out scores and
  comparison rows keep the paper's metric list.

A role cannot change the cohort, split, seeds, labels or scoring keys.
``--validate-only`` prints the shared ``training`` plan and each role's effective
plan under ``training_by_role``. The report keeps both. It also records a
``selection`` entry for each role and seed with the rule, the number of
validations, the zero-based best epoch and its validation score. A validation monitor
that is missing or not finite stops the run before it can select a checkpoint.

Evaluate saved weights
----------------------

Point ``SAVED_RUN`` at the complete private directory printed by a training run.
Only use runs you trust. The sample cache contains pickled Python objects.
Keep the cache, root report and both model directories together when moving
a run. An aggregate export or a standalone checkpoint is insufficient.

.. code-block:: bash

   python -m pyhealth.reproductions "$EXPERIMENT" \
     --evaluate-from "$SAVED_RUN" --output-dir "$OUTPUT_DIR" --device cpu

In Python, pass ``evaluate_from=Path("saved-run")`` to ``experiment.run()`` in
place of ``data_root``. Choose an output parent outside the saved run.
The runner writes a fresh report and leaves the training run in place.
Use the original training directory for each subsequent evaluation.

Each rescore takes deviations from the current YAML and withheld paper gaps
from the current command. Check the original ``result.json`` before rescoring.
Copy any still-applicable deviations into ``controls.deviations`` and repeat
``--exclude-paper-gap`` for each metric that remains incomparable. Omitting a
flag restores that comparison in the new report.

Keep the dataset, task, patient split, seeds and model pair unchanged. You
can add or remove cited metrics supported by the same fitted checkpoints.
Each role's effective training settings must match the fitted run. Replay
preserves checkpoint selection evidence when the original run recorded it.

For each seed the runner matches both processor snapshots to one cached schema, verifies
the saved sample indices and patient groups, and loads each role's
``best.ckpt``. It scores the original test samples without loading raw data,
refitting processors or training. Missing or inconsistent artifacts stop the
comparison. Use a compatible checkout and dependencies. The runner does not
verify code equivalence across revisions or restore optimizer state.

The report preserves the original training settings and lists the requested
scoring keys in ``evaluation_metrics``. It records the scoring revision alongside
the original training revision and metric names. The portable command uses
``$SAVED_RUN`` in place of the private path.

Interpret results
-----------------

The runner checks that train, validation and test patient groups are nonempty,
disjoint and identical across roles for each seed. Both roles must return a
finite score for every requested metric on exactly the requested seeds.
Failed checks prevent the combined report. Private per-model artifacts can
still exist after a failure.

The combined ``result.json`` in the private run root contains the citation,
reported values, deviations, configuration, commit, portable command,
per-seed scores and arithmetic means.

For each metric, the runner averages each model's test scores across seeds.
It then reports two signed differences.

* ``port_minus_paper`` subtracts the published value from the PyHealth port's
  mean score. This field is null when the paper comparison is withheld.
* ``port_minus_baseline`` subtracts the baseline's mean score from the port's
  mean score.

For example, if the port averages 0.82 AUROC, the paper reports 0.84 and
the baseline averages 0.78, the differences are −0.02 and +0.04, respectively.

Use ``--exclude-paper-gap pr_auc`` to withhold a gap when definitions differ.
Repeat for additional metrics and record the reasons in ``controls.deviations``.

.. list-table::
   :header-rows: 1
   :widths: 75 25

   * - Metrics
     - Preferred mean
   * - AUROC and average precision variants, accuracy, balanced accuracy, precision, recall, F1, Jaccard and Cohen’s kappa
     - Higher
   * - Brier scores, MAE, MSE, Hamming loss, KL divergence and calibration errors
     - Lower
   * - ``calibration_slope``, ``oe_ratio``
     - Closest to 1
   * - ``calibration_intercept``
     - Closest to 0

For example, a positive port-minus-baseline difference favors the port for
AUROC and the baseline for mean absolute error. Differences in preference
within 1e-12 count as ties. Other keys have
unspecified direction and no winner. These are descriptive comparisons.

Export a report
---------------

Add ``--export`` to also write the combined report under
``leaderboard/research/rq5/<dataset>/<task>/<fully-qualified-port>/result.json``.
Only one export can occupy each dataset, task and port path. Changing the
paper, split or model parameters still targets the same file. If it exists,
the CLI refuses to start. Omit ``--export`` to keep additional runs in separate
private directories.

Review all free text for private information before exporting.
Export requires a clean ``pyhealth/`` tree, including untracked
source files. If the revision changes or the tree is dirty at the end of the
run, results stay private. Rescoring for export also requires an original
training report with ``local_source_changes: false``.

The runner records the Git commit from the checkout automatically. Keep the
experiment YAML reusable across revisions and document external model versions
separately. The command uses the portable variables above in place of local paths.

How the runner uses ModelBenchmark
----------------------------------

``ModelReproduction`` inherits dataset loading, patient splitting and per-seed
evaluation from ``ModelBenchmark``. It overrides ``_train_and_test`` to apply
each role’s training settings, record checkpoint selection and restore the
best validation checkpoint before scoring. Replay reads the saved splits,
processors and checkpoints from the same per-seed directories.

Two private benchmark helpers keep the workflows consistent.

* ``pyhealth.benchmarks._serialization._resolve`` looks up Python targets during
  preflight, training and replay so the same dotted name resolves the same way.
* ``pyhealth.benchmarks.model._write_json`` writes private reports and stages
  CLI exports using a temporary file and atomic rename. Readers see only
  complete JSON. The CLI then links the staged file into the leaderboard
  without overwriting an existing result.

API reference
-------------

.. autoclass:: pyhealth.reproductions.Experiment
   :no-inherited-members:
   :members: metric_names

.. autofunction:: pyhealth.reproductions.load_experiment

.. autofunction:: pyhealth.reproductions.preflight

.. autoclass:: pyhealth.reproductions.Reproduction
   :no-inherited-members:
   :members: plan, run

.. autoclass:: pyhealth.reproductions.ModelReproduction
   :no-inherited-members:
