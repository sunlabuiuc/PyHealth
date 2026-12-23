# RQ3 AKI transfer

The common launcher runs entry.py once in a fresh offline Python 3.12 process with -IBS, assertions enabled, one CPU and the task directory, pinned PyHealth tree and dependencies on sys.path. Use runpy.run_path with run_name="__main__" and no task arguments. The launcher owns file verification, authorization, isolation, cache cleanup and result collection. This package does not download or discover data.

Provide absolute RQ3_MIMIC and RQ3_EICU roots, a fresh private TMPDIR, a fresh RQ3_OUT file destination and RQ3_MODE set to demo or full. The mode is supplied by the launcher and recorded verbatim. It does not authenticate the data. A failed run exits nonzero. Discard any partial destination on failure. Only a successful aggregate JSON should enter review.

## Versions and inputs

The previous point-only implementation was validated on MIMIC-IV Demo 2.2 and eICU-CRD Demo 2.0.1 with PyHealth #1927 dfa5e53c6728bce0570c1979353c87c94869f61d. The PyHealth version string 2.2.0 alone is insufficient. Require its AKITransfer, native task definitions and private eICU feature and offset maps. The tested environment uses Python 3.12.13, NumPy 2.4.4, Polars 2.2.0, scikit-learn 1.8.0, CPU execution with PyTorch 2.11.0 and the PyHealth dependencies including pandas. Changes to table names, cohort rules, internal schemas or preprocessing require revalidation.

Use the normalized demo layout. MIMIC uses hosp and icu with the native MIMIC4EHRDataset defaults plus transfers, labevents, chartevents and outputevents. The eICU root needs patient, lab, vitalPeriodic, vitalAperiodic, intakeOutput, respiratoryCharting and nurseCharting with the .csv.gz suffix. AKI does not use infusiondrug. The adapter preserves eICU offsets and joins stays to patients. Both native prefilters run before splitting. The eICU exclusion of hospitals without outcomes uses cohort-wide outcome information. MIMIC uses hourly urine totals whereas eICU keeps hourly maxima of row rates.

## Computation and checks

Each source uses patient splits at cumulative 80% and 90% floors with seeds 42, 1337 and 2024. Native fit inputs are checked against the exact source training stays. No validation selection. Each fixed logistic classifier uses only the current closed hour's 48 processed dynamic fields and 48 missingness indicators. Forward fill and source-training statistics precede scoring. Static fields, label validity, total length and suffixes are excluded from the model. Fit uses zero initialization, float64, 40 full-batch Adam steps at 0.02 and binary cross-entropy. One frozen fit scores source test and the entire target separately. Every evaluation stay is also reprocessed at half length to check prefix agreement.

Each native returned hour receives equal weight. Packed offsets, labels and keys are checked and padding is excluded. Metrics are native AUROC, average precision, 20-bin equal-width positive-class ECE and Brier. A second calculation checks grouped ranks, cumulative precision, residual bins and squared errors within 1e-10. AUROC is null for one class and AP is null without positives, with reasons. All-positive AP is one. ECE and Brier remain available. The native grid may end at onset plus six hours and positives may extend after onset. Returned hours do not establish complete follow-up or real-time measurement availability. Scores are retrospective and must remain separate by domain and seed.

## Full-scale limits

Full mode is an untested interface for a separately authorized run. No full cohort was accessed. MIMIC materializes filtered events and patient partitions. eICU retains selected string tables, joins and sorted blocks. Both task cohorts and per-stay snapshots can coexist. Packed scoring and optimization concatenate all steps of a partition. The 96-column float64 matrix alone needs 768 bytes per real hour, about 7.15 GiB per ten million hours. Concatenation can temporarily double this cost before raw tables, snapshots, sort buffers, optimizer workspace and private disk cache. Batches of 64 do not bound peak memory. Full-scale memory, scratch capacity, row-index limits and runtime have not been measured. Check capacity and table compatibility before a separately authorized run. Stop on resource or alignment failure without silently subsampling or changing the estimator.

## Optional paired intervals

Use the root launcher's `--intervals` option for paired patient-cluster intervals. It creates a fresh private worker process and controls both output paths. Do not set `RQ3_INTERVALS` in the shell. The launcher checks the aggregate pairs before publishing the normalized summaries under `OUT/intervals`. Raw intermediate files are private. Discard incomplete output after a failure.

One source fit per direction and seed serves both roles. The native metric function and interval collector receive the same in-memory arrays. Frozen model checks, packed-hour alignment and prefix checks remain enabled. The interval file is created exclusively before the point file. Only consume both after worker success. On any failure discard the private stage, including incomplete writes after a forced exit. No two-file atomic rename is assumed.

The optional JSON holds aggregate registry sizes, fit seeds, bootstrap settings, unit-weight agreement, peak process RSS in KiB on Linux and eight direction-by-metric summaries. Each has source_domain, target_domain, metric, attempted, valid, invalid, first_invalid, suppression and the three estimate/ci95 objects source, target and degradation. The mode comes from the worker. No samples, draws or model state are exported.

Use 2,000 draws from Random(915), first MIMIC-IV then eICU each time, with replacement over all eligible patients sorted by string ID in each domain. One patient multiplicity applies to every stay and valid hour across both roles and all seeds. Ranking uses one grouping per evaluation cell with half credit for AUROC ties and grouped precision for AP. ECE uses fixed right-closed bins with zero included in the first bin. Empty draws invalidate all metrics. Without positives, AUROC and AP are undefined. Without negatives, AUROC is undefined. Require all three original seed pairs and use complete paired draws separately per metric. Count only the first failure per draw in seed order, source before target. Average seeds equally. Degradation is source minus target for AUROC and AP, target minus source for errors. Linear 2.5% and 97.5% percentiles are suppressed below 1,900 valid draws. These intervals condition on the fitted models. Memory also scales with the total evaluated hours across the twelve cells and per-patient bin summaries. The implementation does not construct 2,000 copies of each cohort.

## Synthetic checks

Use the prepared offline dependency environment, a private TMPDIR, one CPU and a fresh Python process for each command from the task directory.

```bash
python3 -B check_aki_integration.py
python3 -B selftest.py
```

For isolated -IBS workers, put this directory and the prepared dependencies on sys.path and use runpy.run_path with run_name="__main__" for each test. The integration test substitutes both cohort readers and the optimizer with generated rows and a fixed classifier. It checks byte-identical point output, shared probability and label objects, call counts, both interval gates and rejected destinations. The arithmetic test checks explicit replication, exceptional inputs and reuse of counts. Neither test needs any input tables.
