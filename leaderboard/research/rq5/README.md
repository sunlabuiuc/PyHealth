# Validate and run an RQ5 reproduction experiment

Use one YAML file per cited experiment. Group metrics only when they describe
the same cohort, task, split and fitted checkpoint. Only validate trusted
files because resolving a model path imports Python code.

## Validation example

From a PyHealth checkout, validate [example.yaml](example.yaml) without
downloading data. The citation and scores are fictional.

```sh
python -m pyhealth.reproductions leaderboard/research/rq5/example.yaml --validate-only
```

A successful check prints the paper title and resolved plan. An invalid
file or unsupported output returns a nonzero status.

## YAML fields

Every experiment needs `paper`, `controls`, `reproduction` and `baseline`.
Use unique keys and nonblank text.

| Field | Meaning |
| --- | --- |
| `experiment_id` | Optional stable key for the cited outcome and port. Use 1–128 ASCII letters, digits, dots, underscores or hyphens, starting with a letter or digit. |
| `paper.title`, `paper.citation` | Published title and full reference, including a DOI or stable URL when available. |
| `paper.locator` | Optional table, row or figure identifying the claim. |
| `paper.dataset`, `paper.task` | Descriptions from the paper. |
| `paper.metrics` | Nonempty list of mappings, each with a unique PyHealth `name` and finite numeric `reported_value` on the scorer’s scale. |
| `paper.training` | Optional record of the training settings the source reports, such as `epochs: 50`, with a `comment` that cites the section. The runner never reads these values. |
| `controls.dataset`, `controls.task` | Public class names exported by `pyhealth.datasets` and `pyhealth.tasks`. Use a name or a mapping with `name` and `params`. |
| `controls.split.strategy` | Required. Only `patient` is supported. |
| `controls.split.ratios` | Exactly three finite positive fractions in train, validation, test order. Their sum must be within 0.000001 of 1. |
| `assumptions` | Optional current decisions made with incomplete evidence. |
| `deviations` | Optional known departures from the reference. |
| `changelog` | Optional findings and decisions worth retaining for future contributors. |
| `controls.seeds` | Nonempty list of distinct integers from 0 through 4294967295. |
| `controls.training` | Optional training settings shared by both roles. See [Configure training](#configure-training). |
| `reproduction.model` | Fully qualified public class path to a PyHealth BaseModel subclass. |
| `baseline.model` | `logistic_regression` for LogisticRegression or `gru` for RNN with `rnn_type` set to `GRU`. |
| `reproduction.controls_override`, `baseline.controls_override` | Optional training settings for one role. See [Configure training](#configure-training). |

Set constructor arguments directly using `params`. For example, use
`dataset: {name: MIMIC3Dataset, params: {tables: [DIAGNOSES_ICD]}}` in controls,
or add `params: {hidden_dim: 64}` alongside the RNN model. Both model roles
accept optional parameters. Use only public scalar values or lists of scalars.
The validator rejects slashes and backslashes in `params` strings, including
list items. This also rules out labels such as `ICD9/CM`.

Never put paths, credentials or patient information in these fields. Parameters
are included in reports. The runner owns the dataset root, device, seeds
and split. An RNN port can set `params: {rnn_type: GRU}`
under `reproduction`. Baseline shortcuts reserve `rnn_type` so that `gru`
always constructs a GRU.

The validator rejects scalar splits, missing ratios and unknown fields. Keep
local paths and device settings outside the YAML. If a study specifies official
folds, wait for a compatible split strategy instead of substituting random
patient partitions.

Check the citation, cohort, metric definition and scale manually. For instance,
binary `pr_auc` uses average precision. A paper reporting a percentage must be
converted to the corresponding fraction for a scorer returning fractions.

## Document reproduction decisions

Keep the YAML focused on the current recipe. A missing `paper.training` value
means no value was recorded. If you checked the paper or author code, say
which sources you checked and what was missing. Do not fill in the paper's
settings with runner defaults.

These optional lists describe the experiment. They have no effect on training,
checkpoint selection or which comparisons are withheld.

| List | Required fields besides `scope` | When to use it |
| --- | --- | --- |
| `assumptions` | `availability`, `reason` | Explain how you chose a setting with incomplete evidence. |
| `deviations` | `reason` | Describe the reference behavior, the difference and why it remains. |
| `changelog` | `finding`, `decision` | Keep selected findings that explain the current recipe or prevent repeated investigations. |

Set `scope` to `paper`, `controls`, `reproduction` or `baseline`. Each entry
can include a public `reference` and a dotted `parameter` relative to that
section. For example, use `training.batch_size` under `controls` and
`controls_override.training.batch_size` under `baseline`. Omit the parameter
for a broader finding. The validator checks current field names, including
inherited settings. Author-defined paper training fields and constructor
option names remain open. A changelog can refer to a removed setting.

For a conventional EHR experiment, a short note may suffice. This fictional
example documents a choice when the author code is unavailable.

```yaml
assumptions:
  - scope: controls
    parameter: training.trainer.monitor
    availability: code_unavailable
    reference: "Methods, early stopping"
    reason: The paper omits the monitor and the script is unavailable. Use validation loss.
```

Use `unreported` when the sources you inspected omit the value,
`code_unavailable` when you could not inspect the implementation,
`ambiguous` for multiple interpretations or `conflicting` for disagreement
between sources. The [complete example](example.yaml) shows how to record
a learning rate missing from both the paper and example code.

The [HeartLang notebook](../../../examples/heartlang_ptbxl_linear_probe.ipynb)
illustrates a difference outside the training controls. A documentation
fragment for that probe could read as follows.

```yaml
deviations:
  - scope: reproduction
    reason: The probe caches evaluation-mode features. The author script keeps encoder dropout active during training.
    reference: "PyHealth HeartLang PTB-XL linear probe notebook"
changelog:
  - scope: reproduction
    finding: Cached features cannot reproduce a new dropout mask on each training pass.
    decision: Keep the cached probe as an exploratory result and disclose the difference.
```

If adapting a draft YAML with `controls.deviations`, move each reason to a
top-level `deviations` entry and supply its scope. The old key is invalid.
Older saved reports retain their original text alongside newer scoped summaries.

When a question is resolved, update the current lists and retain the finding
in the changelog if it matters. Individual trial results belong in run reports.

Every run captures the validated notes before training or rescoring. The
private report and any aggregate export include the following fields.

| Report field | Contents |
| --- | --- |
| `documentation` | This invocation's structured `assumptions`, `deviations` and `changelog`, including references. Omitted lists become empty lists. |
| `training_provenance.documentation` | On replay, the original training snapshot. A value of `null` means the older report did not record structured notes. |
| `deviations` | Text summaries for the comparison table, such as `controls.dataset: Different study cohort`. Replay keeps inherited summaries and adds new ones unless explicitly corrected. |

For example, if an author later confirms the learning rate, remove the
assumption from the current YAML and record the finding in the changelog.
On replay the original assumption remains under `training_provenance.documentation`.
Changing the fitted learning rate itself requires a new fit.

Review both the original and current notes, including references, for
private information before exporting.

## What a pass means

The validator resolves the targets, inspects a single binary, multiclass,
multilabel, regression, time-series binary or time-series regression output and
calls the registered scorer on synthetic labels and probabilities. Both roles
share the metric names in paper order. Probe scores are discarded. The
validator also checks each role's optimizer and the shared checkpoint
selection rule.

`--validate-only` prints the resolved plan, including each role's effective
training settings, without loading the cohort, building
models, training or creating a run directory. It cannot establish model input
compatibility or the availability of both classes in a real split. Metrics
requiring model-specific context, such as the drug interaction matrix for
`ddi`, are unsupported.

For Python examples, see the [API guide](../../../docs/api/reproductions.rst).
Use the CLI to record a portable invocation or export a report.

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

Both roles train once per seed for all requested metrics. The default
protocol uses 10 epochs, batches of 64, AdamW with learning rate 0.001, weight
decay 0 and maximum gradient norm 5. Trainer restores the checkpoint with the
lowest validation loss before test scoring. [Configure training](#configure-training)
changes these settings. The reproduction runner requires
a saved best checkpoint before scoring. It reuses ModelBenchmark for dataset
loading, splitting and per-seed evaluation. The leaderboard's ModelBenchmark
keeps its own training behavior. The [API guide](../../../docs/api/reproductions.rst#how-the-runner-uses-modelbenchmark)
describes the shared target resolver and atomic JSON writer.

## Configure training

Both roles start from the default protocol above. `controls.training`
changes it for both roles, and `controls_override.training` under
`reproduction` or `baseline` changes it for one role. Each level applies only
the fields it states. Merge the following example into an existing experiment.

```yaml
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
```

- `paper.training` records only what the source reports, so it never changes
  a training plan. Structured values cannot contain slashes or backslashes.
  Use `comment` for free text and `deviations` for known departures.
  Review both for private information before exporting.
- `epochs` and `batch_size` must be positive integers.
- `optimizer.target` is a fully qualified `torch.optim.Optimizer` subclass and
  `optimizer.params` holds its constructor options. Omit `target` to inherit
  the current optimizer (AdamW by default). The runner matches target paths
  exactly, including on replay. Changing the path resets inherited parameters
  even if both paths refer to the same class. Supply a positive finite learning
  rate when changing paths. Write `0.001` or `1.0e-3` because the YAML loader
  reads `1e-3` as text. Optimizers that require a closure, such as `LBFGS`,
  are rejected.
- Set `trainer.weight_decay` to a nonnegative number. Trainer applies zero
  decay to biases and LayerNorm weights. It sets decay on both parameter
  groups, so the runner rejects `optimizer.params.weight_decay`. Positive
  decay requires an optimizer with a `weight_decay` constructor parameter.
- `trainer.max_grad_norm` is the clipping norm. Omit it to inherit the shared
  norm, give a positive number or set `null` to disable clipping.
- `trainer.monitor` and `trainer.monitor_criterion` select the checkpoint and
  stay shared by both roles. The default is validation `loss` with `min`. Any
  other monitor is a scorer key for the task with a known better direction,
  such as `roc_auc` with `max`. Metrics compared by distance from a target,
  such as `oe_ratio`, cannot be monitors. A monitor that is not a paper
  metric is computed on validation samples only. Held-out scores and
  comparison rows keep the paper's metric list.

A role cannot change the cohort, split, seeds, labels or scoring keys.
`--validate-only` prints the shared `training` plan and each role's effective
plan under `training_by_role`. The report keeps both. It also records a
`selection` entry for each role and seed with the rule, the number of
validations, the zero-based best epoch and its validation score. A validation monitor
that is missing or not finite stops the run before it can select a checkpoint.

## Explore named variants

Keep the main experiment in one YAML and put optional trials in a separate
file. The [example variants](variants.yaml) run an unchanged reference, a lower
learning rate for the port, and shared weight decay. Preview all three before
loading the cohort.

```sh
EXPERIMENT=leaderboard/research/rq5/example.yaml
VARIANTS=leaderboard/research/rq5/variants.yaml
python -m pyhealth.reproductions "$EXPERIMENT" --variants "$VARIANTS" --validate-only
```

For your own experiment, set those variables to the files you prepared.
Run all listed variants or select one by its unique name.

```sh
python -m pyhealth.reproductions "$EXPERIMENT" --variants "$VARIANTS" \
  --data-root "$DATA_ROOT" --output-dir "$OUTPUT_DIR"

python -m pyhealth.reproductions "$EXPERIMENT" --variants "$VARIANTS" \
  --variant lower-learning-rate --data-root "$DATA_ROOT" --output-dir "$OUTPUT_DIR"
```

Each entry starts from the same base YAML. Only the named entries run.
A name alone requests an unchanged fit. Use an optional `description` to
explain the question behind a trial. Names follow the `experiment_id` character
rules and must be unique within the file.

- Change shared settings through `controls.training`. Under either model role,
  change constructor `params` or `controls_override.training`. The paper,
  dataset, task, split, seeds and model classes stay fixed.
- Explicit settings replace the corresponding YAML fields. Lists replace
  earlier lists. Changing the optimizer class discards the previous class's
  parameters at that level. Role overrides still take precedence over shared
  training settings. Check `training_by_role` in the preview.
- The CLI preflights all selected plans before the first fit. It then trains
  both roles for each trial in file order. Each fit gets a fresh private
  directory, cache, checkpoints and training ID. A runtime failure stops the
  remaining trials and leaves completed reports in place.
- Reports share the base `experiment_id`. The `variant` field records the name,
  description when supplied and explicit changes. Read it alongside the base
  documentation and the resolved `configuration`. A variant is exploratory,
  even when named `reference`. The CLI keeps it out of the main export.

To rescore a specific trial, point `SAVED_RUN` at its original private directory.

```sh
python -m pyhealth.reproductions "$EXPERIMENT" --variants "$VARIANTS" \
  --variant lower-learning-rate --evaluate-from "$SAVED_RUN" --output-dir "$OUTPUT_DIR"
```

The selected name and fitted settings must match. Replay preserves the original
variant record. If a finding changes the main recipe, update the experiment
YAML and its changelog, then run the main experiment without `--variants`.

## Evaluate saved weights

Point `SAVED_RUN` at the complete private directory printed by a training run.
Only use runs you trust. The sample cache contains pickled Python objects.
Keep the cache, root report and both model directories together when moving
a run. An aggregate export or a standalone checkpoint is insufficient.

```sh
python -m pyhealth.reproductions "$EXPERIMENT" \
  --evaluate-from "$SAVED_RUN" --output-dir "$OUTPUT_DIR" --device cpu
```

Choose an output parent outside the saved run.
The runner writes a fresh report and leaves the training run in place.
Use the original training directory again for each subsequent evaluation.

Keep the dataset, task, patient split, seeds and model pair unchanged. You
can add or remove cited metrics as long as at least one remains and the
same checkpoints support them.

Each role's effective training settings must match the fitted run. Replay
applies the YAML settings to the defaults recorded at training time, so a
later change to a runner default does not invalidate an unchanged recipe.
This also applies when a variant switches optimizers. Replay uses the original
default class to decide which parameters the switch discards. It never imports
an optimizer from the saved report. A preview of a new fit uses today's defaults
and can fail even when the original fit can still be rescored.
Older reports use the original fixed defaults. Removing a configured
override still fails if it changes the effective settings. Explicitly
stating a default is equivalent to inheriting it. Requesting 10 epochs for
a role fitted with 50 stops replay before any report is written.

For each seed the runner matches both processor snapshots to one cached
schema, verifies the saved sample indices and patient groups, and loads
each role's `best.ckpt`. It scores the original test samples without loading raw data,
refitting processors or training. Missing or inconsistent artifacts stop the
comparison. Use a compatible checkout and dependencies. The runner does not
verify code equivalence across revisions or restore optimizer state.

### Review changes to disclosures

Replay leaves the training directory untouched. In the new report,
`training_provenance` holds the original disclosures, `documentation` holds
the evaluation YAML notes, and `deviations` lists the effective summaries.
The `deviation_changes` record explains the difference.

| Field | Meaning |
| --- | --- |
| `inherited` | Training summaries that still apply, including omissions. |
| `omitted` | Inherited entries missing from the evaluation YAML. Replay warns and retains them. |
| `added` | New evaluation notes that do not replace a training entry. |
| `corrected` | One-based links from the training list to replacement entries in the evaluation list. A null evaluation index records a withdrawal. |

Reordering entries has no effect. Matching uses the full note, including
its reference. For older text-only reports, an identical reason or scoped
summary counts as a match. Editing a note without declaring a correction
keeps the original and records the edit as an addition.

To replace a note, omit its old wording from the evaluation YAML and add the
replacement. For example, if the first training deviation misidentified the
metric definition and the second evaluation entry explains the correction,
run the following after checking that the paper comparison is valid.

```sh
python -m pyhealth.reproductions "$EXPERIMENT" \
  --evaluate-from "$SAVED_RUN" --output-dir "$OUTPUT_DIR" \
  --correct-deviation 1 2 --reinstate-paper-gap pr_auc \
  --correction-reason "Confirmed the paper uses average precision."
```

Count from one in the saved report's `deviations` and the evaluation YAML's
`deviations`, respectively. Use `--correct-deviation 1 remove` to withdraw
an incorrect entry without a replacement. Repeat the flag for other changes
covered by the same reason. The reason is recorded under `correction.reason`.

A deviation correction alone leaves withheld gaps in place. Only an explicit
`--reinstate-paper-gap` can restore a withheld comparison. Replay warns and
records restored metrics in `correction.reinstated_paper_gaps`. Other withheld
metrics stay excluded when scored. A reason is required for corrections,
including changes to previously cited paper values. Adding or dropping scoring
keys alone does not justify a correction reason. Review free text before export.

Replay validates the original paper record against the current `paper` schema.
Unrecognized top-level paper fields stop replay. Keep extra reported training
settings under `paper.training` and cite the source in its `comment` field.

### Identify experiments and verify checkpoints

| Report field | What it identifies |
| --- | --- |
| `experiment_id` | One cited outcome and port, shared across repeated fits and evaluations. |
| `training_run_id` | The original fit of both roles across all seeds. Every evaluation refers back to this fit. |
| `run_id` | A unique invocation. It equals `training_run_id` when training and changes on each rescore. |

For example, set `experiment_id: study-table-2-mortality` at the top of
the YAML to keep the same key across edits to the citation. Otherwise the
runner generates a deterministic UUID from the citation, locator, published
dataset and task descriptions, and reproduction model path. Give distinct
claims explicit keys if those fields coincide. A rescore inherits the saved
key even when correcting the citation. A conflicting explicit key stops replay.
These keys support joins across reports. There is no central registry.

For older fits without run IDs, replay derives the training identity from the
canonical aggregate report. Identical legacy reports cannot be distinguished.
If the original paper record is unavailable, the experiment key is specific
to that legacy fit.

Each evaluation includes `training_report_sha256` for the original report.
New fits also record `checkpoint_sha256` for each role and seed. Replay
checks all selected weight files against those hashes before loading them.
Older runs lack this check and omit the field on replay. Matching hashes
do not establish that the data, source code or reported settings were correct.

Existing training reports without explicit exclusions recover them from
null paper gaps in the original summary. Missing evidence is recorded as
`null`. If both the summary and explicit exclusions are missing, replay
withholds each original metric's gap by default. After verifying a comparison,
use `--reinstate-paper-gap` with a reason to restore that specific gap for
this evaluation. The training snapshot still records the missing evidence.

The report preserves the original training settings and lists the requested
scoring keys in `evaluation_metrics` alongside the original `training_metrics`.
It retains both revisions and copies the original checkpoint selection when
available. Older runs without `selection` omit it on replay. The portable command uses `$SAVED_RUN`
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
Repeat for additional metrics and record the reasons in `deviations`.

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
An existing export is preserved. Review all free text for private information
before exporting. Export requires a clean `pyhealth/` tree, including untracked
source files. If the revision changes or the tree is dirty at the end of the
run, results stay private. Rescoring for export also requires an original
training report with `local_source_changes: false`.

The runner records the Git commit from the checkout automatically. Keep the
experiment YAML reusable across revisions and document external model versions
separately. The command uses the portable variables above in place of local paths.
