# eICU mortality subgroup demonstration

Run these two local scripts from the repository root on PyHealth PR #1924 at 5aa2226110bff89f2d6de0edf2e3ce49c19c9885 with the adjacent examples added. The exact script digests and data manifest are recorded in the review inventory. Use [eICU Collaborative Research Database Demo v2.0.1](https://physionet.org/content/eicu-crd-demo/2.0.1/) from PhysioNet under the linked data license. Data credit goes to Johnson, Pollard, Badawi and Raffa, PhysioNet (2021), [doi 10.13026/4mxk-na84](https://doi.org/10.13026/4mxk-na84). No source data are distributed. Set DATA to the directory containing the seven original gzip files and MANIFEST to the unmodified SHA256SUMS.txt. Use new private output directories. The examples require CPU PyHealth with its test dependencies and no Python optimization flags.

```sh
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 POLARS_MAX_THREADS=1 MKL_NUM_THREADS=1
python -B -m examples.yaib_eicu_demo "$DATA" "$MANIFEST" "$OUT/holdout"
python -B -m examples.oof_eicu_demo "$DATA" "$MANIFEST" "$OUT/oof"
```

## Primary check

Use a local in-memory table reader with the native YAIBMortalityEICU cohort, event processing and target. The seven files are patient, lab, vitalPeriodic, vitalAperiodic, intakeOutput, respiratoryCharting and nurseCharting. Keep patients together across ICU stays. The input is a single number, the fraction of finite feature bins across the first 24 complete hours. It excludes static fields and bin 24, which can include observations after 24 hours. This uses measurement offsets. The recording time for every result has not been verified. The cohort rules use future stay length and observation gaps, making this a retrospective reproducibility check.

Fit a full-batch logistic model using the native ModelBenchmark and Trainer over the fixed 80/10/10 patient splits for seeds 42, 1337 and 2024. Use Adam for 10 epochs with learning rate 0.05, initial slope 0.5, intercept −2 and classification threshold 0.5. Check test keys against a separately ordered manifest. Recalculate probabilities, pairwise AUROC, accuracy, loss and population standard deviations independently.

The demonstration assumes admission-time availability for recorded demographic attributes solely to test grouping. Leave unmapped values unknown. Do not infer race from ethnicity. Withhold the sex-based minimum and range together if either recorded group has fewer than five distinct patients for either outcome, more than 5% of stays are unclassified or assignments conflict for the same patient. These are internal reporting rules. A missing pair for any seed suppresses both summaries. The output directory includes a version key. Only the resulting aggregate JSON belongs under the task/model result path.

## Supplement after the original split analysis

The small primary test sets lacked subgroup outcome support. Keep those missing values. Separately permute patients into five folds per seed. Train a fresh density logit on four folds and evaluate the remaining fold, with the same hyperparameters and no tuning. Use one out-of-fold prediction per eligible stay per seed. A custom training loop handles these folds within ModelBenchmark. Pooled predictions come from different fitted models whose score scales can vary. This descriptive sensitivity analysis cannot replace the primary test split or establish a clinical disparity. No cross-validation results go on the leaderboard.
