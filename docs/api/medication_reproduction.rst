Medication scoring and private prediction replay
================================================

These utilities provide the scoring and prediction-cache foundation for
RQ5 / BTY-107. They do not train models, run an LLM, select a cohort or
establish that a paper's performance has been reproduced.

Scoring contract
----------------

One :class:`~pyhealth.reproductions.predictions.MedicationPredictions` holds
one seed's labels and multiple arms' predictions, sharing exactly the same
patient/visit rows and ordered medication vocabulary. For GiantMed, the arms
can be a selected SafeDrug backbone, its refined probabilities and a GRU
baseline. The caller must align those predictions before constructing the
object and record how the models and resources were obtained.

Decisions use ``probability >= threshold``. All arms use that same threshold
and explicitly aligned DDI matrix.

* Jaccard, F1 and average precision are computed per visit, averaged within
  each patient, then across patients. ``pr_auc`` denotes average precision,
  not trapezoidal area. Empty target/prediction sets have Jaccard/F1 zero;
  targets without positive labels have average precision zero.
* DDI rate is the total number of interacting predicted unordered pairs
  divided by all predicted unordered pairs across visits. Either direction
  of an asymmetric adjacency denotes an interaction. Diagonal entries are
  ignored. A set of predictions with no pairs has DDI rate zero.
* ``mean_medications`` defaults to patient averaging. Pass
  ``medication_count_aggregation="visit"`` for a visit-weighted count. This
  option changes no other metric. Record the chosen convention with results.

The patient-averaged convention follows the released GiantMed LLM evaluator.
Its released SafeDrug helper uses visit weighting for medication counts;
choose one convention consistently for all arms rather than mixing them.
See `GiantMed <https://doi.org/10.1145/3770854.3780297>`_ and the
`reference evaluator <https://github.com/lvhangkenn/GiantMed/blob/39c4879cfee4df0ade68fe5bd30e4b0457b0f6c3/LLM/LLM_refine.py#L253>`_.

Synthetic example
-----------------

From a checkout with PyHealth installed:

.. code-block:: python

   from pathlib import Path
   from tempfile import TemporaryDirectory

   from pyhealth.reproductions.medication_metrics import score_medication_predictions
   from pyhealth.reproductions.predictions import (
       MedicationPredictions, load_prediction_cache, save_prediction_cache,
   )

   batch = MedicationPredictions(
       medication_codes=["A", "B"],
       ddi_medication_codes=["A", "B"],
       patient_ids=["synthetic-patient"],
       visit_ids=["synthetic-visit"],
       y_true=[[1, 0]],
       probabilities={"backbone": [[0.4, 0.6]], "refined": [[0.8, 0.2]]},
       ddi_adj=[[0, 1], [1, 0]],
       seed=42,
       provenance={"kind": "synthetic", "code_revision": "example"},
   )
   original_scores = score_medication_predictions(batch)

   # For persistent runs, choose an owner-only directory outside any Git checkout.
   with TemporaryDirectory() as directory:
       path = save_prediction_cache(Path(directory) / "predictions.npz", batch)
       restored = load_prediction_cache(path)
       assert score_medication_predictions(restored) == original_scores

Private cache contract
----------------------

The versioned NPZ stores labels, probabilities for every arm, patient/visit
identifiers, both medication orders, adjacency, threshold, seed and
JSON-compatible provenance. Arrays are copied and made read-only; provenance
is copied and frozen. Loading validates the schema, dimensions, values,
identity uniqueness and medication ordering with ``allow_pickle=False``.
Unknown format versions are rejected. Saving never replaces an existing run,
and only a complete file is published.

Both saving and loading require a location outside Git checkouts, including
worktrees. New directories use mode 0700 and the cache uses mode 0600.
Existing directories and files must have owner-only permissions on POSIX;
the functions do not change permissions of existing paths. On other systems,
configure equivalent access controls yourself. File symlinks are rejected.

This file is private patient-level material, not an anonymized report. Keep
it on the authorized data filesystem. The scorer returns only arm names and
aggregate metrics; it never includes IDs, labels, predictions or free-text
provenance. There is no automatic export of the cache or its provenance.

Replay recomputes metrics from saved predictions without training, loading
models or making LLM calls. Generating new predictions is a new experiment.
The cache retains the rows needed for future paired patient resampling, but
these utilities do not yet compute confidence intervals or define a
cross-seed/fold uncertainty protocol. They are independent of the pending
shared-runner changes in PR #1898.

API
---

.. autoclass:: pyhealth.reproductions.predictions.MedicationPredictions

.. autofunction:: pyhealth.reproductions.medication_metrics.score_medication_predictions

.. autofunction:: pyhealth.reproductions.predictions.save_prediction_cache

.. autofunction:: pyhealth.reproductions.predictions.load_prediction_cache
