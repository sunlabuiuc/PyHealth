Reproductions
=============

Use :mod:`pyhealth.reproductions` to compare one published experiment with
a PyHealth implementation and a simple baseline. The runner uses
:doc:`benchmarks` to evaluate both roles on the same patient partitions.
For each metric, the runner averages each model's test scores across seeds.
It then reports two signed differences.

* ``port_minus_paper`` subtracts the published value from the PyHealth port's
  mean score. This field is null when the paper comparison is withheld.
* ``port_minus_baseline`` subtracts the baseline's mean score from the port's
  mean score.

For example, if the port averages 0.82 AUROC, the paper reports 0.84 and
the baseline averages 0.78, the differences are −0.02 and +0.04, respectively.
See :doc:`../research/rq5_port_reproducibility` for the research question.

Validate an experiment
----------------------

From a PyHealth checkout, try the fictional example below. Only load trusted
configurations because resolving a model imports its Python module.

.. literalinclude:: ../../leaderboard/research/rq5/example.yaml
   :language: yaml

.. code-block:: bash

   python -m pyhealth.reproductions leaderboard/research/rq5/example.yaml --validate-only

A successful preflight means the registered scorer returned the requested keys
on synthetic inputs. Check definitions and units against the paper yourself.
For example, binary ``pr_auc`` computes average precision. Validation cannot tell
whether a model accepts the real samples or whether the test set includes both
classes. Metrics requiring a model-specific interaction matrix, including
``ddi``, remain unsupported.

Train or rescore
----------------

Use an editable Git checkout and a prepared cohort for a real comparison.
Keep metrics together only when they share a checkpoint. Dataset and task
names also accept a mapping with ``name`` and optional ``params``. Model roles
accept ``params`` alongside ``model``. These arguments appear in reports, so
keep private data and paths out of the YAML.

.. code-block:: python

   from pathlib import Path
   from pyhealth.reproductions import Reproduction, load_experiment

   run = Reproduction(load_experiment(Path("experiment.yaml")))
   print(run.plan())
   report = run.run(data_root=Path("/data/cohort"),
                    output_dir=Path.home() / "private-runs", on_start=print)
   print(report["summary"])

Each invocation creates a private directory. Keep the cache, split files,
checkpoints and processors together. To score additional metrics, update the
cited metrics and pass the original directory as ``evaluate_from`` in place of
``data_root``. Only open trusted saved runs because processors use pickle.
Rescoring preserves the original training settings and requires matching
dataset, task, models, seeds and splits. It does not resume training.

The runner checks every requested score for both roles and every seed before
comparing means. A positive port-minus-baseline difference favors the port
for AUROC but favors the baseline for mean absolute error. Check the reported
direction and winner. An unspecified direction leaves the winner unset.

How the runner uses ModelBenchmark
----------------------------------

``ModelReproduction`` inherits dataset loading, patient splitting and per-seed
evaluation from ``ModelBenchmark``. It overrides ``_train_and_test`` to enforce
shared training settings and restore the best validation checkpoint before
scoring. Replay reads the saved splits, processors and checkpoints from the
same per-seed directories.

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
