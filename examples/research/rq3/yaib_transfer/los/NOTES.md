# LOS task for the offline RQ3 runner

Keep [entry.py](entry.py), [los_pipeline.py](los_pipeline.py), [los_intervals.py](los_intervals.py) and [cluster_los.py](cluster_los.py) together in the runner's `los/` directory. [check_los.py](check_los.py) exercises the worker on generated arrays.

## Optional interval output

Use the root launcher's `--intervals` option for paired patient-cluster intervals. It creates a fresh private worker process and controls both output paths. Do not set `RQ3_INTERVALS` in the shell. The launcher checks the aggregate pairs before publishing the normalized summaries under `OUT/intervals`. Raw intermediate files are private. Discard incomplete output after a failure.

The worker preflights both paths, serializes both complete payloads and uses exclusive file creation with mode 0600 for dual output. It writes the point file last. An ordinary write failure triggers best-effort removal of files created by that call. Two files cannot be committed atomically. Discard a failed or interrupted stage even if one file exists. The parent is responsible for trusted directories, OS isolation and cleanup after abrupt termination.

## Interval semantics

The ordinary evaluator sends its already restored, valid hours to an in-memory accumulator after the native score checks. It retains the original model and nontraining-replacement control. Enabling intervals adds no training, model selection, forward pass, label restoration or split. The accumulator groups all stays of one patient within the same domain, using absolute error sums, squared error sums and valid hours. It never serializes these tables.

- Use 2,000 draws from Python Random seeded with 915. Draw a full registry's size with replacement in each domain, MIMIC-IV then eICU, using sorted patient keys. A single domain draw supplies both roles, all three seeds and both metrics. Patients outside a particular source test split contribute zero to that cell.
- Within each seed, pool valid hours and take the RMSE square root before averaging across seeds. Calculate the paired change as target minus source. Each metric requires all three seed pairs for the original and each retained draw. Incomplete original support stops dual publication. An invalid draw loses its whole triple in that metric and direction. Report the first detected reason per failed draw. The internal validity rule suppresses intervals below 1,900 of 2,000. Use linear 2.5th and 97.5th percentiles of retained draws.
- The interval JSON carries task, units, scope, fit and bootstrap seeds, replicate count, method descriptions, aggregate audit and four `results`. Each result contains source and target domains, metric, attempted, valid and invalid counts, fraction valid, reasons and any suppression reason. Each of `source`, `target` and `degradation` carries `estimate` and `ci95_percentile`. A suppressed interval is null. No patient keys, fitted weights, raw errors, paths or draw vectors are returned.
- `max_native_point_delta_hours` compares the 24 captured hourly scores with the same invocation's point report. `max_point_delta_grouped_hours` independently checks the patient grouping against those scores. `temporary_cache_removed` refers to the nested task cache. The launcher owns its outer scratch directory.
- Intervals condition on fixed fits and splits. They quantify evaluation-patient sampling only. The two numeric tables require 144 bytes per eligible patient in addition to keys, native transfer data, temporary draw arrays and runtime overhead. No cross-task draw alignment is implied.

## Synthetic integration checks

Use the same isolated Python environment, a private writable `TMPDIR` and the trusted checkout described below. Repeat `--site` for any additional installed dependency roots. No dataset path is accepted.

```sh
python3.12 -IBS los/check_los.py --tree "$TREE"
```

The test replaces both loaders and every optimizer call with synthetic arrays and a fixed function. It exercises the real transfer processors, split, isolation control, evaluation, restoration and entry point. It checks point-byte equality, unchanged call counts, direct repetition of valid hours in every draw, threshold boundaries, both mode labels and failure cleanup. The full-mode label test also uses generated inputs.

## Invocation and dependencies

Launch a fresh Python 3.12 process with `-IBS` and assertions enabled. Put this directory, the trusted checkout and the installed dependency directories on the import path. The shared launcher calls `runpy.run_path(str(entry), run_name="__main__")` with no task arguments. It supplies offline execution, source and input verification, a private working directory and resource limits. The task has no installer, downloader or standalone launcher.

| Variable | Contract |
|---|---|
| `RQ3_MIMIC` | Absolute MIMIC-IV root containing `hosp/` and `icu/` |
| `RQ3_EICU` | Absolute eICU-CRD root containing the normalized compressed tables |
| `RQ3_MODE` | Exactly `demo` or `full`. The launcher must match the mode to the inputs |
| `RQ3_OUT` | New aggregate JSON file with an existing parent. Creation is exclusive |
| `RQ3_INTERVALS` | Optional new absolute local JSON file for this task's aggregate intervals |
| `TMPDIR` | Fresh private scratch for this invocation, writable and disposable |

Original point-only task tested with Python 3.12.13, PyHealth 2.2.0 and the RQ3 transfer implementation corresponding to revision `dfa5e53c6728bce0570c1979353c87c94869f61d`, NumPy 2.4.4, Polars 2.2.0 and PyTorch 2.11.0 on CPU. The PyHealth dependencies, including regression metric support, must already be importable. A version string alone cannot establish that the transfer module is present. The eICU projection relies on that revision's feature specifications, table offsets and LOS cohort logic. The MIMIC-IV loader uses its matching dataset configuration and event schema. Different releases, column names, units or table conventions require validation before results can be compared.

The original point-only demo used MIMIC-IV Clinical Database Demo 2.2 and eICU-CRD Demo 2.0.1. Input names are case sensitive. Each item below has the suffix `.csv.gz`.

- MIMIC-IV `hosp/` uses `patients`, `admissions`, `transfers`, `labevents` and `d_labitems`. The `icu/` directory uses `icustays`, `chartevents` and `outputevents`.
- eICU uses `patient`, `lab`, `vitalPeriodic`, `vitalAperiodic`, `intakeOutput`, `respiratoryCharting` and `nurseCharting`. The shared layout's `infusiondrug.csv.gz` is unused by LOS.

## Protocol and output

Each direction and seed gets a fresh transfer object and model. Source patients are assigned 80/10/10 using seeds 42, 1337 and 2024. The validation partition is reserved. No model selection occurs. Six gradient steps at learning rate 0.04 start from zero. Batches of 32 stays contribute in proportion to their valid hourly bins. The input uses processed albumin, alkaline phosphatase and ALT in the current bin and the three corresponding within-stay prefix means. Static fields, labels, identifiers, future values, length and padding are excluded from the predictor.

The native outcome is remaining integer ICU hours capped at 168. Each stay contributes bins from zero through the smaller of its floored duration and 168, inclusive. Source-fitted scaling is inverted without clipping to the training range. Bins already include within-hour observations. These are retrospective estimates with no assumption of real-time availability.

The point JSON contains six `runs` with both `source_test` and `target_test`. `metrics_hours` includes hourly MAE and RMSE pooled across valid bins, and stay MAE and RMSE giving each stay equal weight. The latter RMSE takes the square root after averaging within-stay mean squared errors. Zero truths remain valid. Counts, sums and diagnostic flags are aggregate. An empty required partition preserves the seed and emits null metrics with `undefined_reason` equal to `Empty split blocks transfer.` Other integrity failures stop the task with a nonzero exit. No patient records, fitted parameters or file paths are returned.

The checks cover exact split membership, fitting again after replacing all nontraining rows, unchanged source state, suffix replacement and truncation, padding invariance, zero gradients at pads, inverse scaling and an independent NumPy reconstruction. Temporary caches are local to the invocation. Shared provenance, permission checks and cross-task aggregation belong to the launcher.

## Full-data resource limits

This is an in-memory reference. It collects the projected MIMIC-IV event frame before partitioning, and holds joined eICU measurement blocks while iterating patients. It then retains both cohorts' task outputs. The transfer class copies grids into an indexed snapshot. The isolation control builds a second view. Training holds packed batches, and scoring keeps keyed predictions and restored arrays. Peak memory depends on projected event counts, eligible hours and temporary join and sort buffers. Reducing the model batch size alone cannot bound these allocations.

No full-data runtime or memory requirement has been established. Demo resource use is insufficient to size a full run. Large releases may exceed available memory, temporary storage or the installed Polars index capacity. Streaming or partitioned execution would require separate equivalence tests for patient grouping, observation ordering, source-only transforms, gradient weighting and paired scores.
