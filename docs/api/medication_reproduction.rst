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

Paired GiantMed reproduction runner (draft)
------------------------------------------

``examples/drug_recommendation/giantmed_reproduction.py`` trains SafeDrug and
an RNN with GRU cells on the same patient-level train/validation/test split,
restores each model's lowest-validation-loss checkpoint, and applies GiantMed
only to held-out SafeDrug scores. Raw and processed visits must match exactly;
no patient can occur in more than one split. The current medication target is
removed before refinement; training-patient samples alone supply retrieval and
MEDI evidence. SafeDrug uses conditions and procedures; the GRU also receives
prior medication history. GiantMed additionally uses prior medication history,
retrieval and interaction evidence. These feature differences should be
considered when interpreting comparisons.

The scoring contract above is used for all three arms. The report gives the
GiantMed-minus-GRU gaps, GiantMed-minus-SafeDrug diagnostic gaps, and paired
patient-cluster percentile intervals for each arm and comparison. Each
interval resamples held-out patients within one fitted seed; it is **not** an
interval over training seeds. Run separate seeds and use ``--summarize`` for
between-seed means and sample standard deviations. Random seeds are not the
paper's five cross-validation folds.

The draft, human-readable paper and study metadata is in
``leaderboard/research/rq5/giantmed_mimic3_protocol.yaml``. This independent
runner is not yet a configuration for the shared BTY-104 runner in
`PR #1898 <https://github.com/sunlabuiuc/PyHealth/pull/1898>`_; integration
must be coordinated after that API is settled. The reference reports and this
runner's cohort, vocabulary, features, training settings, batch-prompt policy,
metric and fold definitions must be assessed before interpreting any paper
gap. ``paper_comparable`` therefore remains false and no numerical paper gap
is generated automatically.

Demo run
~~~~~~~~

From the repository root with PyHealth's declared dependencies installed::

   PYTHONHASHSEED=0 python examples/drug_recommendation/giantmed_reproduction.py --demo \\
       --private-dir /tmp/bty107-demo-seed0 \\
       --output /tmp/bty107-demo-seed0-result.json \\
       --epochs 1 --bootstrap-replicates 40 --seed 0

The demo fixes its label vocabulary from the public ATC ontology, independent
of the demo patients, and uses unambiguous PyHealth NDC-to-ATC3 mappings. It
excludes ambiguous/unmapped NDCs, uses an offline deterministic
fake responder and disables MEDI. This mapping and responder are not the
paper's resources or model. The tiny demo is a pipeline check, not a
performance result. The public terminology cache may require downloads on
first use. Local Dask workers need permission to bind local sockets.

Full-data run for a credentialed maintainer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Obtain the authorized MIMIC-III cohort, reference NDC-to-RxCUI and RxCUI-to-ATC
files, MEDI indications, an ingredient cache, and a local Qwen3-8B model and
tokenizer. Confirm their provenance and use the credentialed dataset only
under its data-use agreement. Full mode requires all those resources, uses
``local_files_only=True`` for model loading and has no remote LLM adapter.
``--model-revision`` must identify the local model's public revision; it is
caller-supplied and is not independently checked. Use a fresh private directory
outside a Git checkout for each seed::

   PYTHONHASHSEED=0 python examples/drug_recommendation/giantmed_reproduction.py \\
       --root /secure/mimic-iii/1.4 \\
       --ndc-rxcui /secure/resources/ndc2rxnorm_mapping.txt \\
       --ndc-atc /secure/resources/ndc2atc_level4.csv \\
       --medi /secure/resources/MEDI.csv \\
       --ingredient-cache /secure/resources/ingredients.json \\
       --model-path /secure/models/Qwen3-8B \\
       --model-revision Qwen/Qwen3-8B@REPLACE_WITH_REVISION \\
       --private-dir /secure/bty107/seed0 \\
       --output /secure/bty107/seed0-result.json \\
       --seed 0 --epochs 10 --bootstrap-replicates 1000 --device cuda

The defaults use a 2/3, 1/6, 1/6 patient split; Adam at 0.001; inclusive
[0.3, 0.7] boundary; top-three retrieval; 0.5 decision threshold; local
Qwen temperature 0.7; 4,096 counted prompt tokens and candidate batching.
The paper also describes five-fold cross-validation without fully resolving
its relation to the reported split. The released refiner differs in its
boundary and temperature. Prompt wording, batching, data processing and
training also differ; these runs must not be presented as an exact paper
reproduction without further verification. No third-party model is contacted.

Run further seeds with distinct private/output paths. After reviewing their
provenance and the per-seed intervals, summarize compatible results::

   python examples/drug_recommendation/giantmed_reproduction.py \\
       --summarize /secure/bty107/seed0-result.json /secure/bty107/seed1-result.json \\
       --output /secure/bty107/summary.json

Full-run seed summaries require the same known, clean commit and matching
configuration/resource provenance. They do not combine the per-seed bootstrap
intervals or call the seeds folds. The full command and result must be reviewed
against the settled shared RQ5 contract before merging.

MEDI uses ``all_medi`` with previous-visit rescue enabled and ancestor matching
disabled. The report includes training-index ingredient coverage and counts
of evidence-filter invocations by status; a pair may be counted more than
once when prompts are batched. Inspect missing mappings and ingredients before
interpreting the filter as equivalent to the paper's resources.

The selected checkpoints, processed dataset cache and aligned prediction cache
are private and may contain patient-sensitive information. They are saved in
the owner-only private directory; checkpoints and predictions use owner-only
file permissions. Do not commit or publish them. Only the aggregate JSON may
be considered for export after disclosure review. It reports mapping coverage,
resource and vocabulary fingerprints, generator/template provenance,
refinement success/failure/truncation counts, software and hash-seed settings,
and documented limitations; it
does not export patient IDs, raw prompts or responses. A generator failure
retains that visit's SafeDrug score and increments ``failed_visits``; malformed
or incomplete outputs are counted in ``statuses``. Interpret or rerun those
visits before treating the refinement as a complete experiment.

Private predictions can be rescored without retraining or LLM calls::

   python examples/drug_recommendation/giantmed_reproduction.py \\
       --replay /secure/bty107/seed0/predictions.npz \\
       --output /secure/bty107/seed0-rescored.json \\
       --bootstrap-replicates 1000

Replay exports aggregate values only. It labels the original run kind and
never claims paper comparability. To repeat a new refinement, run a new
experiment rather than treating replay as a fresh model or LLM run.
