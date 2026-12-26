# Validate and run an RQ5 reproduction experiment

Use one YAML file per cited experiment. Group metrics only when they describe
the same cohort, task, split and fitted checkpoint. From a checkout with
PyHealth installed, run

```sh
python -m pyhealth.reproductions experiment.yaml --validate-only
```

Only validate trusted files. Resolving a model path imports Python code.
The command prints the paper title and exits with status zero when the
preflight passes. An invalid file or unsupported output returns a nonzero status.

## Validation example

A ready-to-validate copy is available in [example.yaml](example.yaml).

Save this synthetic configuration as `experiment.yaml`. The citation and scores
are fictional. The real class names let you check the configuration without
downloading data.

```yaml
paper:
  title: "Synthetic binary study"
  citation: "Example A. Synthetic binary study. Example Journal. 2025;1:1–5."
  locator: "Table 1"
  dataset: "Synthetic cohort"
  task: "Binary outcome prediction"
  metrics:
    - name: roc_auc
      reported_value: 0.84
    - name: pr_auc
      reported_value: 0.52

controls:
  dataset: PhysioNet2012Dataset
  task: PhysioNet2012Mortality
  split:
    strategy: patient
    ratios: [0.8, 0.1, 0.1]
  seeds: [42, 1337]
  deviations:
    - "The configured cohort differs from the fictional study cohort."

reproduction:
  model: pyhealth.models.rnn.RNN

baseline:
  model: logistic_regression
```

## YAML fields

All four sections are required. Use unique keys and nonblank text.

| Field | Meaning |
| --- | --- |
| `paper.title`, `paper.citation` | Published title and full reference, including a DOI or stable URL when available. |
| `paper.locator` | Optional table, row or figure identifying the claim. |
| `paper.dataset`, `paper.task` | Descriptions from the paper. |
| `paper.metrics` | Nonempty list of mappings, each with a unique PyHealth `name` and finite numeric `reported_value` on the scorer’s scale. |
| `controls.dataset`, `controls.task` | Public class names exported by `pyhealth.datasets` and `pyhealth.tasks`. Use a name or a mapping with `name` and `params`. |
| `controls.split.strategy` | Required. Only `patient` is supported. |
| `controls.split.ratios` | Exactly three finite positive fractions in train, validation, test order. Their sum must be within 0.000001 of 1. |
| `controls.deviations` | Optional list of nonblank descriptions of differences from the paper. An empty or omitted list means no deviations were recorded. |
| `controls.seeds` | Nonempty list of distinct integers from 0 through 4294967295. |
| `reproduction.model` | Fully qualified public class path to a PyHealth BaseModel subclass. |
| `baseline.model` | `logistic_regression` for LogisticRegression or `gru` for RNN with `rnn_type` set to `GRU`. |

Set constructor arguments directly using `params`. For example, use
`dataset: {name: MIMIC3Dataset, params: {tables: [DIAGNOSES_ICD]}}` in controls,
or add `params: {hidden_dim: 64}` alongside the RNN model. Both model roles
accept optional parameters. Use only public scalar values or lists of scalars.
Never put paths, credentials or patient information in these fields. Parameters
are included in reports. The runner owns the dataset root, device, seeds,
split and training settings. An RNN port can set `params: {rnn_type: GRU}`
under `reproduction`. Baseline shortcuts reserve `rnn_type` so that `gru`
always constructs a GRU.

The validator rejects scalar splits, missing ratios and unknown fields. Keep
local paths and device settings outside the YAML. If a study specifies official
folds, wait for a compatible split strategy instead of substituting random
patient partitions.

Check the citation, cohort, metric definition and scale manually. For instance,
binary `pr_auc` uses average precision. A paper reporting a percentage must be
converted to the corresponding fraction for a scorer returning fractions.

## What a pass means

The validator resolves the targets, inspects a single binary, multiclass,
multilabel, regression, time-series binary or time-series regression output and
calls the registered scorer on synthetic labels and probabilities. Both roles
share the metric names in paper order. Probe scores are discarded.

`--validate-only` prints the resolved plan without loading the cohort, building
models, training or creating a run directory. It cannot establish model input
compatibility or the availability of both classes in a real split. Metrics
requiring model-specific context, such as the drug interaction matrix for
`ddi`, are unsupported.

## Inspect a plan in Python

`load_experiment` checks the YAML structure. Constructing a `Reproduction`
resolves the targets and checks the scorer. You can inspect the plan without
starting a run.

```python
from pathlib import Path
from pyhealth.reproductions import Reproduction, load_experiment

experiment = load_experiment(Path("experiment.yaml"))
reproduction = Reproduction(experiment)
print(reproduction.plan())
```

For a prepared experiment, `reproduction.run(data_root=Path("data"),
output_dir=Path("runs"))` returns the aggregate report. Use the CLI to record
a portable invocation and optionally export to the RQ5 leaderboard directory.

## Run a comparison

From a Git checkout with PyHealth installed in editable mode, supply a trusted
experiment, a prepared local dataset root and a private directory for runs.
The example above is for validation only. For training, the dataset must accept
`root`, `dev` and `cache_dir` alongside any supplied parameters. Both models
must accept the same task samples and support construction with `dataset=train`
and the indicated baseline parameters.

```sh
python -m pyhealth.reproductions "$EXPERIMENT" \
  --data-root "$DATA_ROOT" --output-dir "$OUTPUT_DIR" --device cpu
```

`--data-root` defaults to `PYHEALTH_DATA_ROOT`. The output parent defaults to
`~/.pyhealth/rq5/runs`. Relative paths start at the caller's working directory.
Each invocation creates and prints a unique private run directory. Keep the
entire directory private, including caches, patient splits, logs, processors
and checkpoints. Keep it outside the checkout. The default device is CPU.
CUDA and MPS are optional.

Both roles train once per seed for all requested metrics. The shared protocol
uses 10 epochs, batches of 64, AdamW with learning rate 0.001, weight decay 0
and maximum gradient norm 5. Trainer restores the checkpoint with the lowest
validation loss before test scoring. The reproduction runner requires
a saved best checkpoint before scoring. It reuses ModelBenchmark for dataset
loading, splitting and per-seed evaluation. The leaderboard's ModelBenchmark
keeps its own training behavior. The [API guide](../../../docs/api/reproductions.rst#how-the-runner-uses-modelbenchmark)
describes the shared target resolver and atomic JSON writer.

## Evaluate saved weights

Point `SAVED_RUN` at the complete private directory printed by a training run.
Only use runs you trust. The sample cache contains pickled Python objects.
Keep the cache, root report and both model directories together when moving
a run. An aggregate export or a standalone checkpoint is insufficient.

```sh
python -m pyhealth.reproductions "$EXPERIMENT" \
  --evaluate-from "$SAVED_RUN" --output-dir "$OUTPUT_DIR" --device cpu
```

In Python, use `reproduction.run(evaluate_from=Path("saved-run"),
output_dir=Path("runs"))`. Choose an output parent outside the saved run.
The runner writes a fresh report and leaves the training run in place.
Use the original training directory again for each subsequent evaluation.

Each rescore takes deviations from the current YAML and withheld paper gaps
from the current command. Check the original `result.json` before rescoring.
Copy any still-applicable deviations into `controls.deviations` and repeat
`--exclude-paper-gap` for each metric that remains incomparable. Omitting a
flag restores that comparison in the new report.

Keep the dataset, task, patient split, seeds and model pair unchanged. You
can add cited metrics supported by the same fitted checkpoints. For each seed
the runner matches both processor snapshots to one cached schema, verifies
the saved sample indices and patient groups, and loads each role's
`best.ckpt`. It scores the original test samples without loading raw data,
refitting processors or training. Missing or inconsistent artifacts stop the
comparison. Use a compatible checkout and dependencies. The runner does not
verify code equivalence across revisions or restore optimizer state.

The report preserves the original training settings and lists the requested
scoring keys in `evaluation_metrics`. It records the scoring revision and metrics alongside the original
training revision and metric names. The portable command uses `$SAVED_RUN`
in place of the private path.

## Interpret and export results

The runner checks that train, validation and test patient groups are nonempty,
disjoint and identical across roles for each seed. Both roles must return a
finite score for every requested metric on exactly the requested seeds.
Failed checks prevent the combined report. Private per-model artifacts can
still exist after a failure.

The combined `result.json` in the private run root contains the citation,
reported values, deviations, configuration, commit, portable command,
per-seed scores and arithmetic means. Each summary row shows the port mean
minus the paper value and the port mean minus the baseline mean. Use
`--exclude-paper-gap pr_auc` to withhold a gap when definitions differ.
Repeat for additional metrics and record the reasons in `controls.deviations`.

| Metrics | Preferred mean |
| --- | --- |
| AUROC and average precision variants, accuracy, balanced accuracy, precision, recall, F1, Jaccard and Cohen’s kappa | Higher |
| Brier scores, MAE, MSE, Hamming loss, KL divergence and calibration errors | Lower |
| `calibration_slope`, `oe_ratio` | Closest to 1 |
| `calibration_intercept` | Closest to 0 |

Differences in preference within 1e-12 count as ties. Other keys have
unspecified direction and no winner. These are descriptive comparisons.

Add `--export` to also write the combined report under
`leaderboard/research/rq5/<dataset>/<task>/<fully-qualified-port>/result.json`.
Only one export can occupy each dataset, task and port path. Changing the
paper, split or model parameters still targets the same file. If it exists,
the CLI refuses to start. Omit `--export` to keep additional runs in separate
private directories.

Review all free text for private information
before exporting. Export requires a clean `pyhealth/` tree, including untracked
source files. If the revision changes or the tree is dirty at the end of the
run, results stay private. Rescoring for export also requires an original
training report with `local_source_changes: false`.

The runner records the Git commit from the checkout automatically. Keep the
experiment YAML reusable across revisions and document external model versions
separately. The command uses the portable variables above in place of local paths.
