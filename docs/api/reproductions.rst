Reproductions
=============

Use :mod:`pyhealth.reproductions` to compare one published experiment with
a PyHealth implementation and a simple baseline. The runner uses
:doc:`benchmarks` to evaluate both roles on the same patient partitions.
For each metric it reports the paper value, both test means and the signed
differences from the port. See :doc:`../research/rq5_port_reproducibility`
for the research question.

Validate an experiment
----------------------

The `RQ5 workflow guide <https://github.com/sunlabuiuc/PyHealth/blob/master/leaderboard/research/rq5/README.md>`_
covers YAML fields, validation limits, rescoring and export rules.
From the checkout root, inspect the fictional example without loading data.
Use only trusted configurations because resolving a model imports Python code.

.. code-block:: python

   from pathlib import Path
   from pyhealth.reproductions import Reproduction, load_experiment

   example = Path("leaderboard/research/rq5/example.yaml")
   run = Reproduction(load_experiment(example))
   print(run.plan())

Constructing ``Reproduction`` checks the requested targets and scoring keys.
Call ``plan()`` to validate the optimizer and selection settings for a new fit.
Training also checks these settings before creating the output directory.
Replay compares the recipe with the saved training defaults without constructing
an optimizer. Use ``preflight(experiment)`` for a full check without a runner.

The optional top-level lists ``assumptions``, ``deviations`` and ``changelog``
document unresolved choices, known differences and selected findings.
They leave the executable plan unchanged. Use ``experiment.deviation_summaries``
for the same text list that the runner uses for aggregate reports.
Each report and export records the current structured notes in
``documentation``. On replay, ``training_provenance.documentation`` holds
the original training notes or ``None`` if the saved report predates snapshots.

Explore named variants
----------------------

Use a separate variants file to try explicit training or model parameter
changes. Each variant starts from the same experiment. Call ``plan()`` on
every runner before starting the first fit.

.. code-block:: python

   from pyhealth.reproductions import load_variants

   experiment = load_experiment(example)
   variants = load_variants(example.with_name("variants.yaml"))
   trials = [Reproduction(experiment, variant=v) for v in variants]
   for trial in trials:
       print(trial.variant.name, trial.plan()["training_by_role"])

Each call to a trial's ``run()`` trains a new pair unless you supply
``evaluate_from`` for rescoring. The report records the exploratory changes
under ``variant`` and the effective configuration under ``configuration``.

Train or rescore
----------------

For a real comparison, use an editable checkout, a prepared cohort and
your own experiment file. Keep the private output directory outside the checkout.

.. code-block:: python

   run = Reproduction(load_experiment(Path("experiment.yaml")))
   report = run.run(data_root=Path("/data/cohort"),
                    output_dir=Path.home() / "private-runs", on_start=print)
   print(report["summary"])

Each invocation creates a private directory. Keep the cache, split files,
checkpoints and processors together. To score additional metrics, update the
cited metrics and pass the original directory as ``evaluate_from`` in place of
``data_root``. Only open trusted saved runs because processors use pickle.
Rescoring preserves the original training settings and requires matching
dataset, task, models, seeds, splits and per-role training settings. It does
not resume training. Omitted training deviations trigger a warning and
remain in the effective list. The evaluation's ``deviation_changes`` records
inherited, omitted, added and corrected notes. Pass ``correct_deviations={1: 2}``
to replace the first training entry with the second evaluation entry or
``{1: None}`` to withdraw it. Both require a nonblank ``correction_reason``.
A note correction leaves withheld gaps unchanged.
An explicit ``reinstate_paper_gap`` iterable and ``correction_reason`` argument
to ``run()`` allow a previously withheld paper comparison to be reinstated.
A corrected paper value or metadata also requires a reason. Each evaluation
has a new ``run_id`` and retains the original ``training_run_id``, so repeated
evaluations are not independent fits. ``training_provenance`` retains the
original paper record and disclosures.

An optional top-level ``experiment_id`` groups fits of the same cited outcome
and port. Otherwise the runner derives a stable key from the original paper
metadata and model path. Replay checks any explicit key, resolves the YAML
against the original training defaults and verifies the selected checkpoint
hashes when recorded. Legacy reports use the original fixed defaults.

Both roles train with shared defaults: 10 epochs, batches of 64, AdamW with a
learning rate of 0.001, weight decay 0, gradient clipping at 5 and selection
by the lowest validation loss. ``controls.training`` changes these settings
for both roles and ``controls_override.training`` under ``reproduction`` or
``baseline`` changes them for one role. Checkpoint selection stays shared.
``plan()`` returns the shared settings under ``training`` and each role's
effective settings under ``training_by_role``. ``paper.training`` records the
settings that the cited source reports and never changes a plan. Reports also
record the observed ``selection`` for each role and seed: the rule, the number
of validations and the zero-based best epoch and its validation score. Replay
preserves this evidence when the original run recorded it. The
`RQ5 README <https://github.com/sunlabuiuc/PyHealth/blob/master/leaderboard/research/rq5/README.md#configure-training>`_
lists the supported fields and checks.

The runner checks every requested score for both roles and every seed before
comparing means. A positive port-minus-baseline difference favors the port
for AUROC but favors the baseline for mean absolute error. Check the reported
direction and winner. An unspecified direction leaves the winner unset.

How the runner uses ModelBenchmark
----------------------------------

``ModelReproduction`` inherits dataset loading, patient splitting and per-seed
evaluation from ``ModelBenchmark``. It overrides ``_train_and_test`` to train
each role with its resolved settings, record checkpoint selection and restore
the best validation checkpoint before scoring. Replay reads the saved splits,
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

.. autoclass:: pyhealth.reproductions.Variant
   :no-inherited-members:
   :members: apply

.. autofunction:: pyhealth.reproductions.load_variants

.. autofunction:: pyhealth.reproductions.preflight

.. autoclass:: pyhealth.reproductions.Reproduction
   :no-inherited-members:
   :members: plan, run

.. autoclass:: pyhealth.reproductions.ModelReproduction
   :no-inherited-members:
