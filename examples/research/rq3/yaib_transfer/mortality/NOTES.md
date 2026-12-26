# Mortality transfer

Keep entry.py and mortality_eval.py together. The caller supplies the reviewed PyHealth tree (dfa5e53c lineage), its dependencies and this directory on sys.path. A stock package with the same version may lack the benchmark API or differ in private processor fields, table offsets and feature maps. Demo environment used Python 3.12.13 -IBS, PyHealth 2.2.0, Polars 2.2.0, NumPy 2.4.4, scikit-learn 1.8.0 and PyTorch 2.11.0+cu130 on CPU only. Different releases, row ordering or floating-point backends may affect checks and reproducibility.

## Caller contract

Run once per fresh offline process via runpy.run_path(str(entry), run_name="__main__") with assertions enabled and one CPU thread. Pass no arguments. Supply absolute RQ3_MIMIC and RQ3_EICU roots, private fresh TMPDIR and a new RQ3_OUT file location. Set RQ3_MODE explicitly to demo or full. The launcher must verify provenance, mode, file integrity, permissions and isolation, suppress native streams and dispose of all private caches even on failure. The mode controls the scope label and cannot authenticate the inputs. Accept output only after successful exit. Only aggregate JSON is intended for retention.

Use the normalized compressed CSV layout of MIMIC-IV Demo 2.2 (hosp patients, admissions, transfers, labevents, d_labitems and icu icustays, chartevents, outputevents) and eICU Demo 2.0.1 (the seven case-sensitive names in FILES). No infusiondrug input is used. Native MIMIC filtering precedes task extraction. The eICU reader projects columns and links stays to patients before native task extraction.

## Protocol and limits

Both directions use seeds 42, 1337 and 2024 with source patient partitions 80/10/10, unused validation, no tuning and all eligible opposite-domain stays for target testing. Each stay has equal weight.

Use the pinned YAIBMortalityTransfer implementation. Logistic regression uses mean processed hourly heart rate and age. C=1 is a fixed protocol setting retained in JSON, never a fitted coefficient. Audit source statistics, model and processor immutability, ROC AUC, average precision (pr_auc), 20-bin ECE and Brier error. Preserve nulls and their reasons for undefined scores. The independent AUROC and average precision checks use sorted scores and binary searches. Tied scores receive half credit for AUROC and enter a single threshold for average precision. This check requires O(n log n) time and O(n) extra memory for n observations. The full pipeline has not been timed on restricted releases.

Full mode was reviewed statically. No RAM or runtime guarantee follows from this check. MIMIC materializes and partitions filtered events. eICU joins and sorts projected tables and retains indexed blocks. Both cohorts, processed features, state checks and private scratch storage must fit. No streaming fallback or sampling is applied. Schema changes, invalid links or numerical audit failures may stop execution. These retrospective engineering checks do not establish clinical validity.

## Optional patient-cluster intervals

Use the root launcher's `--intervals` option for paired patient-cluster intervals. It creates a fresh private worker process and controls both output paths. Do not set `RQ3_INTERVALS` in the shell. The launcher checks the aggregate pairs before publishing the normalized summaries under `OUT/intervals`. Raw intermediate files are private. Discard incomplete output after a failure.

The optional collector copies the frozen test predictions in memory during the same six assessments. It checks all twelve cells against this run's point scores and missing reasons. A missing fit, inconsistent score or incomplete cell set fails the interval worker. Undefined evaluation metrics with available predictions retain their reasons. No model or patient output is persisted. The historical D206_exact key is null because a standalone worker cannot attest to a prior artifact. The results object retains the earlier interval schema. Scope follows the explicit mode.

For each task use 2,000 paired patient draws with Python Random(915), MIMIC-IV then eICU. Each domain registry contains sorted unique eligible patients from the complete target cohort. Reuse multiplicities across stays, seeds and roles. Each stay contributes one endpoint. Average source, target and paired degradation equally across the three seeds. Degradation is source minus target for AUROC and AP, target minus source for errors. Any missing pair invalidates that metric for the draw. Report linear 2.5th and 97.5th percentiles only for complete original triples with at least 1,900 valid draws. These intervals condition on the fitted models.

Additional memory scales with total evaluation rows plus aggregate draws. No patient-by-replicate matrix is stored. Mortality sorts scores for each resample. Full-scale runtime and memory remain untested.

## Portable synthetic check

Run in a disposable writable directory with Python 3.12 and NumPy, one thread, using this task's script.

```sh
python3 -IB /absolute/task/check_mortality.py
```

The test substitutes a synthetic evaluator and version stub. It exercises the real entry, collector, bootstrap and file handling without reading clinical data, importing training dependencies or fitting a model. It cannot establish end-to-end performance on real inputs.
