# Changelog

All notable changes to PyHealth are documented here. Versions follow the
`major.minor.patch` scheme; see the
[releases page](https://github.com/sunlabuiuc/PyHealth/releases) for the
corresponding tags and wheels.

## Unreleased

- **`NestedFloatsProcessor` and `DeepNestedFloatsProcessor` forward fill no
  longer copies values across features.** With `forward_fill=True` (the
  default), a missing value was filled first from earlier visits of the same
  feature, then — if no earlier visit had that feature — from the last value
  to its left *within the same visit*. For fixed-width feature vectors (e.g.
  `MultimodalMortalityPredictionMIMIC4`'s lab values) that put one
  measurement's value into another's slot: a missing potassium was filled
  with the neighbouring sodium. The within-visit pass is removed: a missing
  value now falls back to `0.0` when no earlier visit has that feature, as
  with `forward_fill=False`, and padding positions likewise become `0.0`
  instead of repeating the visit's last value. This changes model inputs for
  affected samples and may change published metrics. Processed caches built
  with the old behaviour are rebuilt automatically: both processors now
  carry `_forward_fill_version = 2`, which is part of the cache key.
  Processors pickled before this change lack that attribute; unpickling them
  now defaults `_forward_fill_version` to `1` via `__setstate__`, so their
  `vars()`-based cache key differs from new processors and they do not
  silently reuse stale cross-feature-filled caches. ([#1467](https://github.com/sunlabuiuc/PyHealth/pull/1467))

## 2.2.0 — 2026-12-16

A minor release that greatly widens what PyHealth covers. Since 2.1.0 it adds more than
50 datasets, 160 tasks and 90 models, across EHR, ICU time series,
clinical text, EEG, ECG, sleep, wearables, medical imaging and survival analysis. Many
come from published papers and the CLIMB benchmark. It also adds the YAIB ICU benchmark
on MIMIC-III, MIMIC-IV and eICU with a first leaderboard, a medical-imaging stack
(DICOM and NIfTI processors, segmentation models and metrics), EHR, EEG and ECG
foundation models, AutoImprove guided model search, and clinical, fairness and survival
metrics.

Read **Upgrading from 2.1.0** before you upgrade. Positive-class weighting moved from
the model into the task schema (`BaseModel.set_pos_weight` is gone), Polars 2.2 replaces
Dask, every dataset cache rebuilds once, and several fixes change the results of existing
models and tasks.

### Upgrading from 2.1.0


- **`BaseModel.set_pos_weight` and the label helpers are removed.** Label handling
  now lives on the label processor. `BaseModel.set_pos_weight()`, `get_output_size()`,
  `prepare_y_prob()` and `get_loss_function()` no longer exist, and calling them raises
  `AttributeError`. Set positive-class weighting in the task's output schema:

  ```python
  # 2.1.0
  model = RNN(dataset)
  model.set_pos_weight("balanced", dataset=train)

  # 2.2.0
  output_schema = {"mortality": ("binary", {"pos_weight": "balanced"})}
  # or a fixed weight: ("binary", {"pos_weight": 9.0})
  # multilabel: ("multilabel", {"labels": ["a", "b"], "pos_weight": [2.0, 0.5]})
  ```

  `"balanced"` is fitted on the training patients when you call
  `set_task(task, split=...)`. A per-label list needs `labels=`, so the order is
  explicit. `output_schema={"y": "binary"}` works as before. In custom models, use
  `self.label_processor.output_size()`, `.activation(logits)` and
  `.loss(logits, y_true)`. `model.mode` is now read-only. ([#1389](https://github.com/sunlabuiuc/PyHealth/pull/1389), [#1402](https://github.com/sunlabuiuc/PyHealth/pull/1402))
- **`"multi_hot"` is no longer a label type.** `MultiHotProcessor` is now separate from
  `MultiLabelProcessor`, and `"multi_hot"` in an `output_schema` no longer gives the
  model a label to train on. Building a model fails with, for example, `ValueError: RNN
  has 0 label processors (none); label_processor needs exactly one`. Use
  `"multilabel"`. Inputs are unaffected. ([#1387](https://github.com/sunlabuiuc/PyHealth/pull/1387))
- **Polars 2.2 replaces Dask for building event tables.** ([#1747](https://github.com/sunlabuiuc/PyHealth/pull/1747))
  - *Dependencies:* PyHealth now needs `polars~=2.2.0` (it was `~=1.35.2`) and no longer
    installs `dask[complete]`. Code that uses Polars 1.x, or that relied on PyHealth to
    install Dask, must be updated.
  - *`load_data()` and `load_table()`* on `BaseDataset` and every dataset return a Polars
    `LazyFrame`, not a Dask `DataFrame`. Replace `.compute()` with `.collect()`, and
    pandas or Dask methods with Polars ones. Custom `preprocess_*` hooks still receive a
    narwhals `LazyFrame`, now backed by Polars.
  - *`num_workers`* now sets only the `set_task()` processes. Event tables build on
    Polars's thread pool. To cap its threads and memory, set `POLARS_MAX_THREADS` (for
    example `POLARS_MAX_THREADS=4`) before importing `pyhealth` or `polars`.
  - *Parsing:* invalid UTF-8 bytes in CSV files are replaced instead of stopping the
    build, timezone-aware Parquet timestamps are converted to UTC, and partial FHIR
    dates (`YYYY`, `YYYY-MM`) become the first day of the period.
- **Every dataset cache rebuilds once, and task samples can differ.** Events with the
  same timestamp are now ordered by event type and then by their row in the source
  file. MIMIC diagnoses keep their `seq_num` order, and which of two admissions at the
  same time counts as "last" is now fixed. Before this, four fresh builds of synthetic
  MIMIC-III gave four different `MortalityPredictionMIMIC3` sample sets. The cache key
  changes (`event_format: 2`), so each event table rebuilds on first use. Old cache
  folders can be deleted. ([#1291](https://github.com/sunlabuiuc/PyHealth/pull/1291))
- **Fixes that change results:**
  - *RETAIN and MultimodalRETAIN* applied each visit's attention to the mirror-image
    visit and gave attention to padding, so a record's score depended on its batch.
    Retrain before comparing results or reading `alpha`/`beta`. ([#1435](https://github.com/sunlabuiuc/PyHealth/pull/1435))
  - *A gap inside a patient's history* (an empty visit for a feature) made RNN, RETAIN,
    TCN, their multimodal versions, and every model that reads the last visit
    (StageNet, Agent, AdaCare, ConCare, SafeDrug, GAMENet, MICRON, MoleRec, EHRMamba)
    lose the final visit. Patients without gaps are unchanged. ([#1438](https://github.com/sunlabuiuc/PyHealth/pull/1438))
  - *TCN on numeric sequences, and RNN on `tensor` ones,* could read padding as real
    time steps, because padding was detected after a projection that makes zeros nonzero.
    It is now detected from the raw values, where an all-zero step counts as padding;
    pass a mask to keep real all-zero steps. ([#1834](https://github.com/sunlabuiuc/PyHealth/pull/1834), [#1835](https://github.com/sunlabuiuc/PyHealth/pull/1835))
  - *GAMENet* never used the drug history: its memory was always fed zeros. It now
    reads `drugs_hist` and fails if the field is missing. The built-in
    `DrugRecommendationMIMIC3/4` tasks provide it. ([#1191](https://github.com/sunlabuiuc/PyHealth/pull/1191))
  - *Timeseries processors:* when several rows fell in one time step, a later row's
    missing values erased earlier observed ones. On the MIMIC-IV demo,
    `InHospitalMortalityMIMIC4` lost 13.2% of observed (hour, lab) cells.
    `NestedFloatsProcessor(forward_fill=True)` and StageNet visits wider than the
    fitted width are fixed too. Task caches are not keyed on PyHealth's code, so clear
    them with `clear_task_cache(task)` to get the new values. ([#1492](https://github.com/sunlabuiuc/PyHealth/pull/1492), [#1515](https://github.com/sunlabuiuc/PyHealth/pull/1515), [#1380](https://github.com/sunlabuiuc/PyHealth/pull/1380))
  - *Calibration:* CaliForest now weights calibration from each sample's out-of-bag
    trees only, NeighborhoodLabel no longer counts each calibration point as its own
    neighbour, and HistogramBinning honours `nbins` for multiclass and multilabel
    tasks (it was fixed at 15 bins). ([#1696](https://github.com/sunlabuiuc/PyHealth/pull/1696), [#1217](https://github.com/sunlabuiuc/PyHealth/pull/1217), [#1340](https://github.com/sunlabuiuc/PyHealth/pull/1340))
  - *`VariantClassificationClinVar`* labelled variants with conflicting
    classifications as `Pathogenic`. They are now dropped: on 20k rows, Pathogenic
    samples go from 6,536 to 5,800. ([#1602](https://github.com/sunlabuiuc/PyHealth/pull/1602))
  - *Split sizes:* float error could move one patient or sample to the next part. With
    ratios `[0.7, 0.1, 0.2]`, 10 patients gave an empty validation part. All ratio
    splitters and `PatientSplit` now cut at the exact size, so the same seed can give
    slightly different splits. ([#1507](https://github.com/sunlabuiuc/PyHealth/pull/1507))
  - *eICU mortality and drug recommendation tasks* (`MortalityPredictionEICU`,
    `MortalityPredictionEICU2`, `DrugRecommendationEICU`) did not put a patient's stays
    in order. They are now sorted by discharge year, hospital stay and unit visit, which
    changes the "next stay" labels and drug histories. ([#1862](https://github.com/sunlabuiuc/PyHealth/pull/1862))
  - *Balanced `pos_weight`* gave weight 0 to a label with no negative examples, which
    dropped its positives from the loss. The weight is now 1, with a warning. ([#1821](https://github.com/sunlabuiuc/PyHealth/pull/1821))
  - *`calibration_slope` and `calibration_intercept`* could be NaN when the logistic fit
    overshot; they now converge. The slope is NaN when the predictions separate the
    classes completely. ([#1811](https://github.com/sunlabuiuc/PyHealth/pull/1811))
  - *Bootstrap intervals* leave out resamples whose metric is not finite.
    `bootstrap_ci` and `paired_bootstrap_diff` return their number as `n_nonfinite`,
    also counted in `n_skipped`. ([#1817](https://github.com/sunlabuiuc/PyHealth/pull/1817))
  - *`dev=True`* now keeps 1,000 patients. It used to keep only the first dask
    partition (for example 149 of 1,500). Delete old dev-mode caches, which are not
    rebuilt automatically. ([#1434](https://github.com/sunlabuiuc/PyHealth/pull/1434))
  - *OMOP CDMs with empty `*_datetime` columns* now take event times from `*_date` at
    midnight, where they used to be null. ([#1569](https://github.com/sunlabuiuc/PyHealth/pull/1569))
  - *Multiclass and multilabel label vocabularies* built with `set_task(..., split=...)`
    now include labels seen only in validation or test, so output sizes can grow.
    ([#1402](https://github.com/sunlabuiuc/PyHealth/pull/1402))
  - *Prediction-set metrics* return NaN instead of 0.0 where a rate is undefined, and
    `hits@n` on an empty batch returns NaN. ([#1400](https://github.com/sunlabuiuc/PyHealth/pull/1400), [#1808](https://github.com/sunlabuiuc/PyHealth/pull/1808))
  - *Hyphenated NDC codes* now map to ATC, so pipelines that map NDCs get more ATC
    codes. ([#1792](https://github.com/sunlabuiuc/PyHealth/pull/1792))
- **Errors instead of silent fallbacks:**
  - Removed 1.x classes (`BaseEHRDataset`, `BaseSignalDataset`, `SampleEHRDataset`,
    `SampleSignalDataset`, `Visit`) still import, but constructing one raises
    `NotImplementedError` naming its 2.x replacement. ([#1451](https://github.com/sunlabuiuc/PyHealth/pull/1451))
  - `EEGEventsTUEV` and `EEGAbnormalTUAB` with `compute_stft=True` now require
    `resample_rate=200`; at other rates the STFT silently changed its window and bin
    width. ([#1601](https://github.com/sunlabuiuc/PyHealth/pull/1601))
  - `MultimodalMortalityPredictionMIMIC4` raises `ValueError` when CXR metadata or every
    note table is missing. ([#1485](https://github.com/sunlabuiuc/PyHealth/pull/1485))
  - `TimeImageProcessor(max_images=...)` must be at least 1. Before, 0 kept every image
    and -1 dropped the oldest. ([#1819](https://github.com/sunlabuiuc/PyHealth/pull/1819))
  - `disparate_impact` and `statistical_parity_difference` raise `ValueError` for
    sensitive values other than 0 and 1, which were silently left out, and for inputs of
    different lengths. ([#1876](https://github.com/sunlabuiuc/PyHealth/pull/1876))
  - `split_by_*` ratios must be finite, between 0 and 1, and sum to 1. ([#1251](https://github.com/sunlabuiuc/PyHealth/pull/1251))
  - `multilabel_metrics_fn(metrics=["ddi"])` without `ddi_adj=` raises a clear
    `FileNotFoundError` when `ddi_adj.npy` is missing. `Trainer.evaluate` passes each
    model's own matrix, so most users see no change. ([#1374](https://github.com/sunlabuiuc/PyHealth/pull/1374))
- **Caches and temporary files:**
  - `SampleDataset.close()` and leaving a `with dataset.set_task(...)` block keep the
    task cache. To delete it, use the new `clear_task_cache(task)` or `clear_cache()`.
    ([#1228](https://github.com/sunlabuiuc/PyHealth/pull/1228), [#1466](https://github.com/sunlabuiuc/PyHealth/pull/1466))
  - A build removes only its own temporary folders, so folders left by killed jobs
    under `<cache_dir>/tmp/` must be deleted by hand. ([#1296](https://github.com/sunlabuiuc/PyHealth/pull/1296), [#1366](https://github.com/sunlabuiuc/PyHealth/pull/1366))
  - TUAB/TUEV fallback metadata and Windows caches of URL-rooted datasets rebuild once.
    ([#1470](https://github.com/sunlabuiuc/PyHealth/pull/1470), [#1344](https://github.com/sunlabuiuc/PyHealth/pull/1344))
- **Rewritten datasets:**
  - `CardiologyDataset` now treats each recording as one patient, resamples to 500 Hz
    from each header's real rate, and gives Georgia recordings their real labels. The
    1.x `chosen_dataset` flags still work. ([#1551](https://github.com/sunlabuiuc/PyHealth/pull/1551))
  - `ISRUCDataset` no longer has a `download` argument, because the old URLs time out.
    ([#1486](https://github.com/sunlabuiuc/PyHealth/pull/1486))
  - `SleepEDFDataset` skips recordings whose files are missing, and needs `xlrd` to read
    the `.xls` sheets. ([#1472](https://github.com/sunlabuiuc/PyHealth/pull/1472))
  - FHIR resources whose required reference can't be resolved are dropped and counted,
    so tables can be smaller. ([#1801](https://github.com/sunlabuiuc/PyHealth/pull/1801))
- **Processors and warnings:**
  - `schema()`, `is_token()`, `dim()` and `spatial()` moved from `FeatureProcessor` to
    the new `LegacyFeatureProcessor`. A custom processor that calls `super()` for these
    should subclass `LegacyFeatureProcessor`. ([#1414](https://github.com/sunlabuiuc/PyHealth/pull/1414))
  - PyHealth warnings now point at the line in your code, so
    `filterwarnings(module="pyhealth...")` rules no longer match them; filter by
    message or category. ([#1165](https://github.com/sunlabuiuc/PyHealth/pull/1165))
  - Synthetic-EHR generator checkpoints (CorGAN, GPT-2, HALO, MedGAN, PromptEHR) load
    with `weights_only=True`. ([#1755](https://github.com/sunlabuiuc/PyHealth/pull/1755))
  - `pyhealth.nlp.metrics.Scorer` no longer runs `pip install` at runtime. It warns and
    skips metrics whose packages are missing. ([#1756](https://github.com/sunlabuiuc/PyHealth/pull/1756))
- **License and dependencies:**
  - PyHealth's package metadata now says MIT, matching the repository's `LICENSE`; the
    BSD-3-Clause `LICENSE.md` is removed. ([#1342](https://github.com/sunlabuiuc/PyHealth/pull/1342), [#1362](https://github.com/sunlabuiuc/PyHealth/pull/1362))
  - `litdata>=0.2.71,<0.2.77`: 0.2.71 lets forked DataLoader workers read chunks
    through mmap instead of sharing one file handle, and 0.2.77 turns off the pickle
    deserialization that `SampleDataset` chunks need. Patient-level subsets no longer
    slow down on newer litdata. ([#1330](https://github.com/sunlabuiuc/PyHealth/pull/1330), [#1430](https://github.com/sunlabuiuc/PyHealth/pull/1430), [#1796](https://github.com/sunlabuiuc/PyHealth/pull/1796))
  - `mne>=1.10,<2`: any 1.x release from 1.10 works; it was pinned to 1.10. ([#1833](https://github.com/sunlabuiuc/PyHealth/pull/1833))
  - `pyyaml>=6.0` is now declared; it was already imported for dataset configs. ([#1589](https://github.com/sunlabuiuc/PyHealth/pull/1589))
  - New extras: `pyhealth[imaging]` (pydicom, nibabel, monai), `pyhealth[ptbxl]`
    (`wfdb>=4.2.0`), `pyhealth[dreamt]` (neurokit2) and `pyhealth[hf]` (Hugging Face
    `datasets`). ([#1386](https://github.com/sunlabuiuc/PyHealth/pull/1386), [#1430](https://github.com/sunlabuiuc/PyHealth/pull/1430), [#1187](https://github.com/sunlabuiuc/PyHealth/pull/1187), [#1856](https://github.com/sunlabuiuc/PyHealth/pull/1856), [#1719](https://github.com/sunlabuiuc/PyHealth/pull/1719), [#1850](https://github.com/sunlabuiuc/PyHealth/pull/1850))

### Highlights

- **YAIB ICU benchmark and leaderboard.** The five YAIB cohorts (mortality, kidney
  function, remaining length of stay, AKI, sepsis) for MIMIC-IV, MIMIC-III and eICU
  share one input and label schema, so one model trains on all three. The new
  `pyhealth.benchmarks` package runs models on every split seed from YAML.
  `leaderboard/model/` has the first results, from `RNN_V2` on MIMIC-IV. ([#1338](https://github.com/sunlabuiuc/PyHealth/pull/1338), [#1417](https://github.com/sunlabuiuc/PyHealth/pull/1417),
  [#1423](https://github.com/sunlabuiuc/PyHealth/pull/1423), [#1409](https://github.com/sunlabuiuc/PyHealth/pull/1409), [#1410](https://github.com/sunlabuiuc/PyHealth/pull/1410), [#1329](https://github.com/sunlabuiuc/PyHealth/pull/1329), [#1390](https://github.com/sunlabuiuc/PyHealth/pull/1390), [#1354](https://github.com/sunlabuiuc/PyHealth/pull/1354))
- **Faster, lighter event tables.** Polars streaming replaces Dask. On five MIMIC-IV 3.1
  tables (166.6M events) with 4 threads, the build takes 4.5 minutes and needs 10 GB of
  memory. With Dask and 4 workers it took 10.9 minutes and needed 34 GB. ([#1747](https://github.com/sunlabuiuc/PyHealth/pull/1747))
- **Medical imaging.** `DicomProcessor`, `DicomSeriesProcessor` and `NiftiProcessor`
  load 3D volumes lazily in DataLoader workers. There are segmentation label
  processors, `UNet`, Dice/IoU and detection metrics, patch sampling, and more than
  twenty imaging datasets for dermatology, radiology, pathology, fundus, ultrasound,
  segmentation and detection, most from CLIMB. ([#1386](https://github.com/sunlabuiuc/PyHealth/pull/1386), [#1430](https://github.com/sunlabuiuc/PyHealth/pull/1430), [#1453](https://github.com/sunlabuiuc/PyHealth/pull/1453), [#1454](https://github.com/sunlabuiuc/PyHealth/pull/1454), [#1457](https://github.com/sunlabuiuc/PyHealth/pull/1457))
- **Foundation models.** CLMBR-T and the Context Clues EHR models, frozen LLM record
  encoders, LaBraM (EEG), HeartLang and ECG-JEPA (ECG), MIRA (time-series forecasting),
  ETHOS (MEDS timelines) and CEHR-GPT (OMOP timelines). ([#1554](https://github.com/sunlabuiuc/PyHealth/pull/1554), [#1555](https://github.com/sunlabuiuc/PyHealth/pull/1555), [#1369](https://github.com/sunlabuiuc/PyHealth/pull/1369), [#1730](https://github.com/sunlabuiuc/PyHealth/pull/1730),
  [#1372](https://github.com/sunlabuiuc/PyHealth/pull/1372), [#1617](https://github.com/sunlabuiuc/PyHealth/pull/1617), [#1420](https://github.com/sunlabuiuc/PyHealth/pull/1420), [#1397](https://github.com/sunlabuiuc/PyHealth/pull/1397), [#1782](https://github.com/sunlabuiuc/PyHealth/pull/1782))
- **AutoImprove** (`pyhealth.autoimprove`). An LLM or random search over models,
  training settings and input features. It selects models with cross-validation, and
  adds task cards, explanations, subgroup evaluation, literature-backed feature
  proposals, and optional sandboxed generated code. Tutorial 09 runs on CPU with no API
  key. ([#1316](https://github.com/sunlabuiuc/PyHealth/pull/1316), [#1317](https://github.com/sunlabuiuc/PyHealth/pull/1317), [#1318](https://github.com/sunlabuiuc/PyHealth/pull/1318), [#1319](https://github.com/sunlabuiuc/PyHealth/pull/1319), [#1320](https://github.com/sunlabuiuc/PyHealth/pull/1320), [#1321](https://github.com/sunlabuiuc/PyHealth/pull/1321), [#1465](https://github.com/sunlabuiuc/PyHealth/pull/1465), [#1589](https://github.com/sunlabuiuc/PyHealth/pull/1589), [#1621](https://github.com/sunlabuiuc/PyHealth/pull/1621))
- **One processor for nested sequences.** `JaggedFeatureProcessor` (`"jagged"`) stores
  codes, values and times at any nesting depth with no padding or truncation, and
  supports per-step labels. `RNN_V2` and `SequenceEmbeddingModel` use it, and
  `UnifiedBridge` lets them read fields from the existing processors. ([#1343](https://github.com/sunlabuiuc/PyHealth/pull/1343), [#1347](https://github.com/sunlabuiuc/PyHealth/pull/1347),
  [#1352](https://github.com/sunlabuiuc/PyHealth/pull/1352), [#1353](https://github.com/sunlabuiuc/PyHealth/pull/1353), [#1404](https://github.com/sunlabuiuc/PyHealth/pull/1404), [#1415](https://github.com/sunlabuiuc/PyHealth/pull/1415), [#1416](https://github.com/sunlabuiuc/PyHealth/pull/1416), [#1461](https://github.com/sunlabuiuc/PyHealth/pull/1461))
- **Metrics for clinical use.** `pyhealth.metrics.clinical` (alert rates, net benefit,
  calibration bins, subgroup tables, small cells withheld), group fairness metrics and
  fairness-aware model selection, survival metrics (concordance, IPCW Brier,
  time-dependent AUC), segmentation, detection and anomaly-detection metrics. ([#1318](https://github.com/sunlabuiuc/PyHealth/pull/1318),
  [#1560](https://github.com/sunlabuiuc/PyHealth/pull/1560), [#1557](https://github.com/sunlabuiuc/PyHealth/pull/1557), [#1368](https://github.com/sunlabuiuc/PyHealth/pull/1368), [#1430](https://github.com/sunlabuiuc/PyHealth/pull/1430), [#1672](https://github.com/sunlabuiuc/PyHealth/pull/1672))

### New datasets

Most datasets ship with at least one task.

- **EHR, ICU and claims:**
  - **MIMIC-IV-ED** (`MIMIC4EDDataset`, or `MIMIC4Dataset(ed_root=...)`). ([#1384](https://github.com/sunlabuiuc/PyHealth/pull/1384))
  - **PhysioNet 2012 and 2019 ICU challenges.** ([#1373](https://github.com/sunlabuiuc/PyHealth/pull/1373), [#1790](https://github.com/sunlabuiuc/PyHealth/pull/1790))
  - **HiRID.** ([#1718](https://github.com/sunlabuiuc/PyHealth/pull/1718))
  - **CDC COVID-19 case surveillance.** ([#1616](https://github.com/sunlabuiuc/PyHealth/pull/1616))
  - **VSAC value sets.** ([#1418](https://github.com/sunlabuiuc/PyHealth/pull/1418))
  - **MedMod** (`MedModMIMIC4Dataset`): MIMIC-IV v1.0 with MIMIC-CXR-JPG, with the fixed
    `MedModSplit` and the `MedModInHospitalMortality` task. ([#1637](https://github.com/sunlabuiuc/PyHealth/pull/1637))
  - **TADPOLE** (ADNI), with `ADProgressionPrediction` for the next visit's
    Alzheimer's diagnosis. ([#1835](https://github.com/sunlabuiuc/PyHealth/pull/1835))
  - The default MIMIC-III config adds `services`, `drgcodes` and `cptevents`. The
    default OMOP config adds `observation_period`, `visit_detail`, `observation` and
    `device_exposure`. ([#1422](https://github.com/sunlabuiuc/PyHealth/pull/1422), [#1310](https://github.com/sunlabuiuc/PyHealth/pull/1310))
  - MIMIC-III notes also carry `chartdate`, `iserror` and `charttime_missing`, which
    marks notes whose chart time was filled in from the date. ([#1658](https://github.com/sunlabuiuc/PyHealth/pull/1658))
- **Survival and cancer cohorts:**
  - **METABRIC, GBSG and SUPPORT2**, with the published splits.
  - **Rotterdam** (multi-event survival).
  - **PBC** (competing risks).
  - **SEER.**
  - **TCGA RNA-seq** (BulkRNABert embeddings for 33 cohorts). ([#1427](https://github.com/sunlabuiuc/PyHealth/pull/1427), [#1443](https://github.com/sunlabuiuc/PyHealth/pull/1443), [#1644](https://github.com/sunlabuiuc/PyHealth/pull/1644), [#1642](https://github.com/sunlabuiuc/PyHealth/pull/1642),
    [#1446](https://github.com/sunlabuiuc/PyHealth/pull/1446), [#1561](https://github.com/sunlabuiuc/PyHealth/pull/1561), [#1527](https://github.com/sunlabuiuc/PyHealth/pull/1527))
- **EEG:** CHB-MIT, IIIC, Helsinki neonatal, HUP intracranial, AHEPA dementia, HBN-EEG,
  BCI Competition IV 2a, and CCEP ECoG
  (`CCEPECoGDataset`, with `SPESSOZLocalization`, [#1665](https://github.com/sunlabuiuc/PyHealth/pull/1665)). `SubjectSplit` keeps each subject in a single split.
  ([#1377](https://github.com/sunlabuiuc/PyHealth/pull/1377), [#1378](https://github.com/sunlabuiuc/PyHealth/pull/1378), [#1509](https://github.com/sunlabuiuc/PyHealth/pull/1509), [#1520](https://github.com/sunlabuiuc/PyHealth/pull/1520), [#1512](https://github.com/sunlabuiuc/PyHealth/pull/1512), [#1767](https://github.com/sunlabuiuc/PyHealth/pull/1767), [#1538](https://github.com/sunlabuiuc/PyHealth/pull/1538))
- **Sleep:**
  - HMC, EESM23 ear-EEG, and NSRR SHHS and MESA.
  - `ISRUCDataset` now works on the 2.x API. ([#1505](https://github.com/sunlabuiuc/PyHealth/pull/1505), [#1388](https://github.com/sunlabuiuc/PyHealth/pull/1388), [#1425](https://github.com/sunlabuiuc/PyHealth/pull/1425), [#1486](https://github.com/sunlabuiuc/PyHealth/pull/1486))
- **ECG and wearables:**
  - PTB-XL (`pyhealth[ptbxl]`), Chapman-Shaoxing/Ningbo, and MIT-BIH Arrhythmia.
  - `CardiologyDataset` (PhysioNet/CinC 2020) now works on the 2.x API.
  - WESAD, PMData, and NHANES accelerometry with linked mortality. ([#1187](https://github.com/sunlabuiuc/PyHealth/pull/1187), [#1531](https://github.com/sunlabuiuc/PyHealth/pull/1531), [#1671](https://github.com/sunlabuiuc/PyHealth/pull/1671),
    [#1551](https://github.com/sunlabuiuc/PyHealth/pull/1551), [#1677](https://github.com/sunlabuiuc/PyHealth/pull/1677), [#1675](https://github.com/sunlabuiuc/PyHealth/pull/1675), [#1698](https://github.com/sunlabuiuc/PyHealth/pull/1698))
- **Dermatology:** ISIC 2019, ISIC 2020, HAM10000 (with demographics for fairness
  studies), PAD-UFES-20 and PH2. Patients are lesions or patient IDs where the release has
  them, so a patient split keeps their images together. ISIC 2020 drops its 425 known duplicate images. ([#1541](https://github.com/sunlabuiuc/PyHealth/pull/1541),
  [#1533](https://github.com/sunlabuiuc/PyHealth/pull/1533), [#1537](https://github.com/sunlabuiuc/PyHealth/pull/1537), [#1534](https://github.com/sunlabuiuc/PyHealth/pull/1534), [#1607](https://github.com/sunlabuiuc/PyHealth/pull/1607), [#1560](https://github.com/sunlabuiuc/PyHealth/pull/1560))
- **Radiology, pathology and other imaging:** KiTS23, LNDb, Brain Tumor MRI, CBIS-DDSM
  mammography, BCSS pathology, Jichi diabetic-retinopathy fundus, COVID-BLUES lung
  ultrasound, TMED-2 echocardiography ([#1670](https://github.com/sunlabuiuc/PyHealth/pull/1670)), and ABIDE fMRI. ([#1544](https://github.com/sunlabuiuc/PyHealth/pull/1544), [#1539](https://github.com/sunlabuiuc/PyHealth/pull/1539), [#1547](https://github.com/sunlabuiuc/PyHealth/pull/1547), [#1535](https://github.com/sunlabuiuc/PyHealth/pull/1535), [#1542](https://github.com/sunlabuiuc/PyHealth/pull/1542), [#1536](https://github.com/sunlabuiuc/PyHealth/pull/1536), [#1546](https://github.com/sunlabuiuc/PyHealth/pull/1546), [#1543](https://github.com/sunlabuiuc/PyHealth/pull/1543))
- **Segmentation and detection:**
  - Medical Segmentation Decathlon: Hippocampus, Prostate and Spleen, with
    `download=True`.
  - CHAOS CT/MRI.
  - RSNA Pneumonia.
  - PraNet polyp sets, with the zero-shot GLIP/MIU-VL detector.
  - `PatchDataset` and `PatchSampler` for patch-based training. ([#1453](https://github.com/sunlabuiuc/PyHealth/pull/1453), [#1454](https://github.com/sunlabuiuc/PyHealth/pull/1454), [#1457](https://github.com/sunlabuiuc/PyHealth/pull/1457),
    [#1655](https://github.com/sunlabuiuc/PyHealth/pull/1655), [#1430](https://github.com/sunlabuiuc/PyHealth/pull/1430))
- **Chest ImaGenome:** scene graphs and gold comparisons, linked to MIMIC-IV
  (`MIMIC4ImaGenomeDataset`) for disease-progression prediction. ([#1392](https://github.com/sunlabuiuc/PyHealth/pull/1392), [#1396](https://github.com/sunlabuiuc/PyHealth/pull/1396))
- **Clinical text:** MedLingo clinical jargon (`MedLingoDataset`), read from your own copy
  of the file, with `ClinicalJargonExpansion`. ([#1826](https://github.com/sunlabuiuc/PyHealth/pull/1826))
- **Simulated benchmarks:**
  - `GWASProxySimDataset`, simulated GWAS phenotype imputation.
  - `RiskProgressionSimDataset`, synthetic risk progression. ([#1771](https://github.com/sunlabuiuc/PyHealth/pull/1771), [#1788](https://github.com/sunlabuiuc/PyHealth/pull/1788))

### New tasks

Tasks that came with a new dataset are listed under it above.

- **ICU:**
  - YAIB on MIMIC-IV, MIMIC-III and eICU (see Highlights).
  - `TPCLengthOfStayEICU`, with paper-style lab selection.
  - `ICUReadmissionMIMIC3`, 30-day ICU readmission. ([#1812](https://github.com/sunlabuiuc/PyHealth/pull/1812))
  - `PhysioNet2019Sepsis`, early sepsis prediction, with `split_by_hospital`. ([#1823](https://github.com/sunlabuiuc/PyHealth/pull/1823))
  - `ICUAcuityMIMIC4`.
  - `KnowRareICUMortalityMIMIC4`, and the same task on MIMIC-III and eICU
    (`KnowRareICUMortalityMIMIC3`, `KnowRareICUMortalityEICU`). ([#1849](https://github.com/sunlabuiuc/PyHealth/pull/1849))
  - `VasopressorOnsetMIMIC3/4`.
  - `ShortTermSurvivalMIMIC3`.
  - `PhysioNet2012InHospitalMortality`.
  - `FedWeightMortalityMIMIC3/EICU`. The MIMIC-III task leaves out prescriptions dated on
    the day the 48-hour window ends. ([#1837](https://github.com/sunlabuiuc/PyHealth/pull/1837), [#1853](https://github.com/sunlabuiuc/PyHealth/pull/1853), [#1627](https://github.com/sunlabuiuc/PyHealth/pull/1627), [#1715](https://github.com/sunlabuiuc/PyHealth/pull/1715), [#1383](https://github.com/sunlabuiuc/PyHealth/pull/1383), [#1421](https://github.com/sunlabuiuc/PyHealth/pull/1421), [#1657](https://github.com/sunlabuiuc/PyHealth/pull/1657), [#1695](https://github.com/sunlabuiuc/PyHealth/pull/1695), [#1572](https://github.com/sunlabuiuc/PyHealth/pull/1572),
    [#1794](https://github.com/sunlabuiuc/PyHealth/pull/1794), [#1783](https://github.com/sunlabuiuc/PyHealth/pull/1783))
- **Outcomes and temporal shift:**
  - MEDS outcome tasks: ICU admission, 30-day readmission and prolonged stay, following
    ETHOS-ARES.
  - `InICUMortalityEMDOTMIMIC4` and `TemporalClinicalOutcomePredictionMIMIC4`, which
    train on past years and test on later ones.
  - `SEERTemporalSurvivalPrediction`, which tests on later diagnosis years. ([#1827](https://github.com/sunlabuiuc/PyHealth/pull/1827))
  - `DiscreteTimeSurvivalSupport2`. ([#1825](https://github.com/sunlabuiuc/PyHealth/pull/1825))
  - `FirstDayICUSurvivalMIMIC4`, time to death from first-day vitals and labs. ([#1725](https://github.com/sunlabuiuc/PyHealth/pull/1725))
  - `LabEventTimeMIMIC3`.
  - `ClinicalPresenceMortalityMIMIC3`.
  - `LabNowcastingMIMIC3/4`.
  - `InHospitalSurvivalMIMIC4`.
  - `NextVisitDiagnosisPredictionMIMIC3/4`. ([#1395](https://github.com/sunlabuiuc/PyHealth/pull/1395), [#1760](https://github.com/sunlabuiuc/PyHealth/pull/1760), [#1772](https://github.com/sunlabuiuc/PyHealth/pull/1772), [#1679](https://github.com/sunlabuiuc/PyHealth/pull/1679), [#1557](https://github.com/sunlabuiuc/PyHealth/pull/1557), [#1382](https://github.com/sunlabuiuc/PyHealth/pull/1382),
    [#1368](https://github.com/sunlabuiuc/PyHealth/pull/1368), [#1449](https://github.com/sunlabuiuc/PyHealth/pull/1449))
- **Options on existing tasks** (off by default):
  - `MortalityPredictionOMOP` and `ReadmissionPredictionOMOP` take
    `check_observation_period=True`, and the mortality task also takes `min_followup=`,
    so missing follow-up is not counted as a negative. ([#1584](https://github.com/sunlabuiuc/PyHealth/pull/1584), [#1603](https://github.com/sunlabuiuc/PyHealth/pull/1603), [#1632](https://github.com/sunlabuiuc/PyHealth/pull/1632))
  - `ReadmissionPredictionMIMIC4(min_gap=...)` ignores transfers. ([#1275](https://github.com/sunlabuiuc/PyHealth/pull/1275))
- **EHR + chest X-ray:**
  - `EHRCXRMortalityMIMIC4` and `EHRCXRPhenotypingMIMIC4` feed MedFuse real MIMIC-IV
    data.
  - `MedPatchMortalityMIMIC4` and `MedPatchPhenotypingMIMIC4`, which add clinical notes.
    ([#1847](https://github.com/sunlabuiuc/PyHealth/pull/1847))
  - `MedModDecompensationMIMIC4`.
  - `MIMICCXRStudyClassification`.
  - `DiseaseProgressionMIMIC4`. ([#1394](https://github.com/sunlabuiuc/PyHealth/pull/1394), [#1510](https://github.com/sunlabuiuc/PyHealth/pull/1510), [#1563](https://github.com/sunlabuiuc/PyHealth/pull/1563), [#1680](https://github.com/sunlabuiuc/PyHealth/pull/1680), [#1396](https://github.com/sunlabuiuc/PyHealth/pull/1396))
- **Imaging:**
  - `BarttenderChestXray14Classification`.
  - `TMED2AorticStenosis`, study-level aortic stenosis severity. ([#1670](https://github.com/sunlabuiuc/PyHealth/pull/1670))
  - `COVID19CXRImageGeneration`.
  - ChestX-ray14 samples now carry `patient_id`, so they can be split by patient.
    ([#1742](https://github.com/sunlabuiuc/PyHealth/pull/1742), [#1351](https://github.com/sunlabuiuc/PyHealth/pull/1351), [#1358](https://github.com/sunlabuiuc/PyHealth/pull/1358))
- **Clinical text:**
  - `PatientSummarizationMIMIC4`.
  - `MIMIC3ICD9CategoryClassification`.
  - `PriorExamPreferenceTask`.
  - `DiagnosisEvidenceRetrievalMIMIC3`, which collects the earlier notes for retrieving
    evidence of a diagnosis. ([#1658](https://github.com/sunlabuiuc/PyHealth/pull/1658))
  - EHR-to-text serialization for LLM encoders. ([#1689](https://github.com/sunlabuiuc/PyHealth/pull/1689), [#1663](https://github.com/sunlabuiuc/PyHealth/pull/1663), [#1643](https://github.com/sunlabuiuc/PyHealth/pull/1643), [#1369](https://github.com/sunlabuiuc/PyHealth/pull/1369))
- **Medical codes:**
  - `ValueSetCompletionExtended`, with leakage controls, neighbor votes and title
    matching. ([#1846](https://github.com/sunlabuiuc/PyHealth/pull/1846))
  - `KeepConditionHistoryTask` and `build_keep_cooccurrence`, which prepare diagnosis
    histories and co-occurrence counts for KEEP. ([#1706](https://github.com/sunlabuiuc/PyHealth/pull/1706))
- **ECG:**
  - HeartLang Chapman-Shaoxing and CPSC2018 benchmarks, with their published splits.
  - PTB-XL reduced-lead rhythm, heartbeat-level MI, and multilabel and label-group
    classification.
  - `PTBXLForecasting` and `SleepEDFForecasting`. ([#1571](https://github.com/sunlabuiuc/PyHealth/pull/1571), [#1613](https://github.com/sunlabuiuc/PyHealth/pull/1613), [#1744](https://github.com/sunlabuiuc/PyHealth/pull/1744), [#1562](https://github.com/sunlabuiuc/PyHealth/pull/1562), [#1323](https://github.com/sunlabuiuc/PyHealth/pull/1323),
    [#1573](https://github.com/sunlabuiuc/PyHealth/pull/1573), [#1647](https://github.com/sunlabuiuc/PyHealth/pull/1647))
- **EEG and sleep:**
  - `HBNResponseTimeRegression`.
  - `SleepStagingSequenceISRUC` and `SleepStagingSequenceSleepEDF`.
  - `SHHSMultimodalSleepStaging`.
  - `MultiSignalSleepStaging`.
  - Referential-montage TUAB and TUEV tasks. ([#1774](https://github.com/sunlabuiuc/PyHealth/pull/1774), [#1503](https://github.com/sunlabuiuc/PyHealth/pull/1503), [#1518](https://github.com/sunlabuiuc/PyHealth/pull/1518), [#1688](https://github.com/sunlabuiuc/PyHealth/pull/1688), [#1727](https://github.com/sunlabuiuc/PyHealth/pull/1727), [#1730](https://github.com/sunlabuiuc/PyHealth/pull/1730))

### New models

All new models train with `Trainer` unless noted.

- **EHR sequences and codes:**
  - BEHRT, BiteNet, CHET, UDC and DescEmb.
  - SHy and RobustSHy, self-explaining hypergraph models.
  - Delphi, a generative disease-trajectory model.
  - TemporalSCL, TPC (with an optional mortality head), DuETT (import from
    `pyhealth.models.duett`) and SequenceTransformerNetwork.
  - StepWiseTransformer, TDCNNLSTM, EBCL, GA2M, MAESTRO and JointSeqImage.
  - APRICOT-M, with a pure-PyTorch Mamba block.
  - VisitTransformer, over dense visit vectors. ([#1835](https://github.com/sunlabuiuc/PyHealth/pull/1835))
  - LightGBMModel, beside `XGBoostModel`; it needs `lightgbm`. ([#1846](https://github.com/sunlabuiuc/PyHealth/pull/1846))
  - KnowRare, Diffmv, TRACE, ConceptBottleneckModel, MEME, LabTOP and
    CausalGatedImputer. ([#1517](https://github.com/sunlabuiuc/PyHealth/pull/1517), [#1528](https://github.com/sunlabuiuc/PyHealth/pull/1528), [#1550](https://github.com/sunlabuiuc/PyHealth/pull/1550), [#1529](https://github.com/sunlabuiuc/PyHealth/pull/1529), [#1530](https://github.com/sunlabuiuc/PyHealth/pull/1530), [#1449](https://github.com/sunlabuiuc/PyHealth/pull/1449), [#1721](https://github.com/sunlabuiuc/PyHealth/pull/1721), [#1587](https://github.com/sunlabuiuc/PyHealth/pull/1587), [#1749](https://github.com/sunlabuiuc/PyHealth/pull/1749),
    [#1412](https://github.com/sunlabuiuc/PyHealth/pull/1412), [#1699](https://github.com/sunlabuiuc/PyHealth/pull/1699), [#1740](https://github.com/sunlabuiuc/PyHealth/pull/1740), [#1662](https://github.com/sunlabuiuc/PyHealth/pull/1662), [#1676](https://github.com/sunlabuiuc/PyHealth/pull/1676), [#1424](https://github.com/sunlabuiuc/PyHealth/pull/1424), [#1697](https://github.com/sunlabuiuc/PyHealth/pull/1697), [#1656](https://github.com/sunlabuiuc/PyHealth/pull/1656), [#1549](https://github.com/sunlabuiuc/PyHealth/pull/1549), [#1605](https://github.com/sunlabuiuc/PyHealth/pull/1605), [#1383](https://github.com/sunlabuiuc/PyHealth/pull/1383), [#1421](https://github.com/sunlabuiuc/PyHealth/pull/1421),
    [#1799](https://github.com/sunlabuiuc/PyHealth/pull/1799), [#1382](https://github.com/sunlabuiuc/PyHealth/pull/1382), [#1657](https://github.com/sunlabuiuc/PyHealth/pull/1657), [#1384](https://github.com/sunlabuiuc/PyHealth/pull/1384), [#1399](https://github.com/sunlabuiuc/PyHealth/pull/1399), [#1718](https://github.com/sunlabuiuc/PyHealth/pull/1718), [#1771](https://github.com/sunlabuiuc/PyHealth/pull/1771))
- **Code embeddings:**
  - MedTok (`apply_medtok`).
  - GAME (`init_embedding_with_game`).
  - KEEP (`fit_keep`).
  - LLMCodeTransfer, which moves a predictor across coding systems. ([#1630](https://github.com/sunlabuiuc/PyHealth/pull/1630), [#1633](https://github.com/sunlabuiuc/PyHealth/pull/1633),
    [#1582](https://github.com/sunlabuiuc/PyHealth/pull/1582), [#1666](https://github.com/sunlabuiuc/PyHealth/pull/1666), [#1754](https://github.com/sunlabuiuc/PyHealth/pull/1754))
- **Foundation models:**
  - `HFEHRFoundationModel` (Context Clues) and `CLMBR`. Both are gated on Hugging Face,
    and use the `EHRFoundationModelTask` wrapper on EHRSHOT.
  - `LLMEHREncoder`.
  - MIRA. Its hosted checkpoint is no longer public; pass a local snapshot path.
  - HeartLang and ECGJEPA.
  - LaBraM and T3A.
  - ETHOS and CEHRGPT. ([#1554](https://github.com/sunlabuiuc/PyHealth/pull/1554), [#1555](https://github.com/sunlabuiuc/PyHealth/pull/1555), [#1369](https://github.com/sunlabuiuc/PyHealth/pull/1369), [#1420](https://github.com/sunlabuiuc/PyHealth/pull/1420), [#1636](https://github.com/sunlabuiuc/PyHealth/pull/1636), [#1372](https://github.com/sunlabuiuc/PyHealth/pull/1372), [#1617](https://github.com/sunlabuiuc/PyHealth/pull/1617), [#1730](https://github.com/sunlabuiuc/PyHealth/pull/1730), [#1717](https://github.com/sunlabuiuc/PyHealth/pull/1717),
    [#1397](https://github.com/sunlabuiuc/PyHealth/pull/1397), [#1782](https://github.com/sunlabuiuc/PyHealth/pull/1782))
- **Signals:**
  - EEGNet and CNN2DLSTM.
  - ECGResNet: 1D ResNet-18, 34 and 50, and SE-ResNet-50. ([#1858](https://github.com/sunlabuiuc/PyHealth/pull/1858))
  - DeepSleepNet, SalientSleepNet, SleepKD, WatchSleepNet and Wav2Sleep.
  - ProtoECGNet and its ablations.
  - APN and APEx-GP.
  - MedTsLLMAnomaly.
  - CLIPStress and MotionAge.
  - SPESCNNTransformer, for seizure onset zones. ([#1665](https://github.com/sunlabuiuc/PyHealth/pull/1665))
  - BrainNetworkTransformer. ([#1476](https://github.com/sunlabuiuc/PyHealth/pull/1476), [#1682](https://github.com/sunlabuiuc/PyHealth/pull/1682), [#1518](https://github.com/sunlabuiuc/PyHealth/pull/1518), [#1739](https://github.com/sunlabuiuc/PyHealth/pull/1739), [#1762](https://github.com/sunlabuiuc/PyHealth/pull/1762), [#1650](https://github.com/sunlabuiuc/PyHealth/pull/1650), [#1727](https://github.com/sunlabuiuc/PyHealth/pull/1727), [#1323](https://github.com/sunlabuiuc/PyHealth/pull/1323),
    [#1573](https://github.com/sunlabuiuc/PyHealth/pull/1573), [#1620](https://github.com/sunlabuiuc/PyHealth/pull/1620), [#1634](https://github.com/sunlabuiuc/PyHealth/pull/1634), [#1373](https://github.com/sunlabuiuc/PyHealth/pull/1373), [#1777](https://github.com/sunlabuiuc/PyHealth/pull/1777), [#1672](https://github.com/sunlabuiuc/PyHealth/pull/1672), [#1516](https://github.com/sunlabuiuc/PyHealth/pull/1516), [#1675](https://github.com/sunlabuiuc/PyHealth/pull/1675), [#1702](https://github.com/sunlabuiuc/PyHealth/pull/1702), [#1766](https://github.com/sunlabuiuc/PyHealth/pull/1766))
- **Imaging and multimodal EHR:**
  - UNet.
  - MultimodalMIMIC, for irregular time series and clinical notes. ([#1832](https://github.com/sunlabuiuc/PyHealth/pull/1832), [#1843](https://github.com/sunlabuiuc/PyHealth/pull/1843))
  - MedPatch, confidence-guided fusion of EHR, chest X-rays and notes, any of which may
    be missing. ([#1847](https://github.com/sunlabuiuc/PyHealth/pull/1847))
  - SAMIL, multiple-instance learning over echocardiogram frames. ([#1670](https://github.com/sunlabuiuc/PyHealth/pull/1670))
  - CaMCheX.
  - DiPro.
  - DAFT, EHRCXREarlyFusion, ConVIRT and ConVIRTLinearProbe.
  - SurgicalAggregationModel.
  - GLIP / MIU-VL.
  - BulkRNABert. ([#1430](https://github.com/sunlabuiuc/PyHealth/pull/1430), [#1680](https://github.com/sunlabuiuc/PyHealth/pull/1680), [#1396](https://github.com/sunlabuiuc/PyHealth/pull/1396), [#1398](https://github.com/sunlabuiuc/PyHealth/pull/1398), [#1510](https://github.com/sunlabuiuc/PyHealth/pull/1510), [#1638](https://github.com/sunlabuiuc/PyHealth/pull/1638), [#1704](https://github.com/sunlabuiuc/PyHealth/pull/1704), [#1655](https://github.com/sunlabuiuc/PyHealth/pull/1655), [#1527](https://github.com/sunlabuiuc/PyHealth/pull/1527))
- **Clinical text and LLMs:**
  - HiCu.
  - SIReNs, which picks the notes that best show a dataset shift. ([#1857](https://github.com/sunlabuiuc/PyHealth/pull/1857))
  - JargonExpansionLLM. ([#1826](https://github.com/sunlabuiuc/PyHealth/pull/1826))
  - QueryFocusedEHRModel.
  - RASCCrossEncoder and RASCMLP.
  - EviCare and DearLLM. EviCare takes any `llm(system, prompt) -> str` callable.
  - `TransformersModel` gains `max_length=None`, `max_chunks` for long notes,
    `pooling`, and `encode(texts)`. Its defaults are unchanged. ([#1649](https://github.com/sunlabuiuc/PyHealth/pull/1649), [#1623](https://github.com/sunlabuiuc/PyHealth/pull/1623), [#1608](https://github.com/sunlabuiuc/PyHealth/pull/1608),
    [#1693](https://github.com/sunlabuiuc/PyHealth/pull/1693), [#1599](https://github.com/sunlabuiuc/PyHealth/pull/1599), [#1553](https://github.com/sunlabuiuc/PyHealth/pull/1553), [#1309](https://github.com/sunlabuiuc/PyHealth/pull/1309))
- **Drug recommendation:**
  - ARMR.
  - GiantMed, which refines a trained model's uncertain predictions with an LLM.
    ([#1371](https://github.com/sunlabuiuc/PyHealth/pull/1371), [#1502](https://github.com/sunlabuiuc/PyHealth/pull/1502))
- **Survival:**
  - SurvivalMDN, and HeterogeneousSurvivalMDN with Gaussian and logistic components.
    ([#1725](https://github.com/sunlabuiuc/PyHealth/pull/1725), [#1869](https://github.com/sunlabuiuc/PyHealth/pull/1869))
  - DeepHit and DeepCoxPH.
  - PersonalizedSurvivalMoE and AdjustableSurvivalMoE. ([#1825](https://github.com/sunlabuiuc/PyHealth/pull/1825))
  - SurvivalMoEModel, with fixed experts and top-k routing. ([#1622](https://github.com/sunlabuiuc/PyHealth/pull/1622))
  - CET and DKAFT.
  - TrajSurv.
  - MENSA and Neural Fine-Gray. ([#1279](https://github.com/sunlabuiuc/PyHealth/pull/1279), [#1678](https://github.com/sunlabuiuc/PyHealth/pull/1678), [#1700](https://github.com/sunlabuiuc/PyHealth/pull/1700), [#1659](https://github.com/sunlabuiuc/PyHealth/pull/1659), [#1723](https://github.com/sunlabuiuc/PyHealth/pull/1723), [#1345](https://github.com/sunlabuiuc/PyHealth/pull/1345), [#1458](https://github.com/sunlabuiuc/PyHealth/pull/1458), [#1776](https://github.com/sunlabuiuc/PyHealth/pull/1776),
    [#1368](https://github.com/sunlabuiuc/PyHealth/pull/1368), [#1644](https://github.com/sunlabuiuc/PyHealth/pull/1644), [#1642](https://github.com/sunlabuiuc/PyHealth/pull/1642), [#1446](https://github.com/sunlabuiuc/PyHealth/pull/1446))
- **Generative and federated:**
  - TarDiff.
  - FedWeight, with `tune_lam`.
  - VAE now works on the 2.x API, with sequence and image inputs. ([#1552](https://github.com/sunlabuiuc/PyHealth/pull/1552), [#1578](https://github.com/sunlabuiuc/PyHealth/pull/1578), [#1783](https://github.com/sunlabuiuc/PyHealth/pull/1783),
    [#1795](https://github.com/sunlabuiuc/PyHealth/pull/1795), [#1351](https://github.com/sunlabuiuc/PyHealth/pull/1351), [#1358](https://github.com/sunlabuiuc/PyHealth/pull/1358))
- **More inputs for existing models:**
  - TCN, GRASP, RNN, RETAIN, Agent, StageNet, Transformer and Deepr accept tensor,
    multi-hot, nested and continuous inputs.
  - MLP and LogisticRegression embed timeseries inputs.
  - A dozen models predict without labels in the batch. ([#1433](https://github.com/sunlabuiuc/PyHealth/pull/1433), [#1436](https://github.com/sunlabuiuc/PyHealth/pull/1436), [#1437](https://github.com/sunlabuiuc/PyHealth/pull/1437), [#1440](https://github.com/sunlabuiuc/PyHealth/pull/1440),
    [#1441](https://github.com/sunlabuiuc/PyHealth/pull/1441), [#1315](https://github.com/sunlabuiuc/PyHealth/pull/1315), [#1442](https://github.com/sunlabuiuc/PyHealth/pull/1442))

### Interpretability, calibration and metrics

- **Interpretability:**
  - `GradCAM`, for torchvision CNNs, SparcNet and CNN.
  - `RawAttention`.
  - `UniACS`, which turns SHAP values into an integer clinical point score. It needs
    `shap`. ([#1499](https://github.com/sunlabuiuc/PyHealth/pull/1499), [#1496](https://github.com/sunlabuiuc/PyHealth/pull/1496), [#1577](https://github.com/sunlabuiuc/PyHealth/pull/1577))
- **Calibration and conformal prediction:**
  - `LogisticRecalibration`, for recalibrating a model at a new site.
  - `LabelShift`, `RC3P` and `GroupConditionalConformal`.
  - `score_type="raps"` (Regularized Adaptive Prediction Sets), set with `raps_lambda`
    and `raps_kreg`. ([#1426](https://github.com/sunlabuiuc/PyHealth/pull/1426))
  - `FavMac` checks its inputs. ([#1272](https://github.com/sunlabuiuc/PyHealth/pull/1272), [#1325](https://github.com/sunlabuiuc/PyHealth/pull/1325), [#1332](https://github.com/sunlabuiuc/PyHealth/pull/1332), [#1335](https://github.com/sunlabuiuc/PyHealth/pull/1335), [#1375](https://github.com/sunlabuiuc/PyHealth/pull/1375), [#1513](https://github.com/sunlabuiuc/PyHealth/pull/1513), [#1219](https://github.com/sunlabuiuc/PyHealth/pull/1219))
- **Metrics:**
  - `pyhealth.metrics.clinical`, which rejects mismatched lengths and out-of-range alert
    rates and thresholds. ([#1872](https://github.com/sunlabuiuc/PyHealth/pull/1872))
  - Group fairness metrics with `dto_select` and `minimax_pareto_select`, plus
    `GroupBalancedSampler`.
  - `capacity_fairness_metrics`.
  - Survival metrics. Ties between an event and a censoring time are handled as in
    Harrell's C and R's `prodlim`. ([#1859](https://github.com/sunlabuiuc/PyHealth/pull/1859), [#1860](https://github.com/sunlabuiuc/PyHealth/pull/1860))
  - Time-series metrics check that each sample has as many predictions as labels.
    ([#1854](https://github.com/sunlabuiuc/PyHealth/pull/1854))
  - Segmentation (`dice_score`, `iou_score`, ...) and detection metrics.
  - Anomaly-detection metrics.
  - Value-set metrics.
  - `multilabel_ranking_at_k`.
  - Multilabel prediction-set metrics.
  - `"hits@K"` for any K. ([#1318](https://github.com/sunlabuiuc/PyHealth/pull/1318), [#1806](https://github.com/sunlabuiuc/PyHealth/pull/1806), [#1816](https://github.com/sunlabuiuc/PyHealth/pull/1816), [#1560](https://github.com/sunlabuiuc/PyHealth/pull/1560), [#1557](https://github.com/sunlabuiuc/PyHealth/pull/1557), [#1368](https://github.com/sunlabuiuc/PyHealth/pull/1368), [#1459](https://github.com/sunlabuiuc/PyHealth/pull/1459), [#1430](https://github.com/sunlabuiuc/PyHealth/pull/1430), [#1655](https://github.com/sunlabuiuc/PyHealth/pull/1655),
    [#1672](https://github.com/sunlabuiuc/PyHealth/pull/1672), [#1693](https://github.com/sunlabuiuc/PyHealth/pull/1693), [#1382](https://github.com/sunlabuiuc/PyHealth/pull/1382), [#1400](https://github.com/sunlabuiuc/PyHealth/pull/1400), [#1289](https://github.com/sunlabuiuc/PyHealth/pull/1289), [#1314](https://github.com/sunlabuiuc/PyHealth/pull/1314))

### New processors and core features

- **Processors:**
  - Imaging: `dicom`, `dicom_series`, `nifti` and `image_mask_dir`, plus segmentation
    label processors, `time_region_image` and `vit_embedding`.
  - Signals: `band_power`.
  - Per-step labels: `timeseries_binary`, `timeseries_regression`, and the multiclass
    and multilabel variants, which return `(value, mask)` on the input's time grid and
    require a `timeline`.
  - `jagged`.
  - MEDS tokens: `ethos` and `ethos_context`.
  - `LegacyFeatureProcessor`. ([#1386](https://github.com/sunlabuiuc/PyHealth/pull/1386), [#1430](https://github.com/sunlabuiuc/PyHealth/pull/1430), [#1398](https://github.com/sunlabuiuc/PyHealth/pull/1398), [#1777](https://github.com/sunlabuiuc/PyHealth/pull/1777), [#1337](https://github.com/sunlabuiuc/PyHealth/pull/1337), [#1336](https://github.com/sunlabuiuc/PyHealth/pull/1336), [#1389](https://github.com/sunlabuiuc/PyHealth/pull/1389), [#1429](https://github.com/sunlabuiuc/PyHealth/pull/1429),
    [#1343](https://github.com/sunlabuiuc/PyHealth/pull/1343), [#1415](https://github.com/sunlabuiuc/PyHealth/pull/1415), [#1461](https://github.com/sunlabuiuc/PyHealth/pull/1461), [#1393](https://github.com/sunlabuiuc/PyHealth/pull/1393), [#1397](https://github.com/sunlabuiuc/PyHealth/pull/1397), [#1414](https://github.com/sunlabuiuc/PyHealth/pull/1414))
- **Processor options** (off by default):
  - z-score or min-max `normalization` and `missing_indicators` on the timeseries and
    tensor processors.
  - Label normalization for regression, reported back in original units.
  - A processor can define its own `collate()`, and `get_dataloader` forwards extra
    `DataLoader` arguments. ([#1337](https://github.com/sunlabuiuc/PyHealth/pull/1337), [#1401](https://github.com/sunlabuiuc/PyHealth/pull/1401), [#1343](https://github.com/sunlabuiuc/PyHealth/pull/1343), [#1386](https://github.com/sunlabuiuc/PyHealth/pull/1386))
- **Datasets:**
  - `BaseDataset.clear_cache()` and `clear_task_cache(task)`.
  - Concurrent processes on one `cache_dir` build the event table once, under a file
    lock.
  - Building in Jupyter no longer needs `ipywidgets`. Log messages replace the progress
    bar. ([#1466](https://github.com/sunlabuiuc/PyHealth/pull/1466), [#1366](https://github.com/sunlabuiuc/PyHealth/pull/1366), [#1260](https://github.com/sunlabuiuc/PyHealth/pull/1260), [#1747](https://github.com/sunlabuiuc/PyHealth/pull/1747))
  - `split_by_label` and `split_by_multilabel`, stratified splits for Hugging Face
    datasets (`pyhealth[hf]`). ([#1810](https://github.com/sunlabuiuc/PyHealth/pull/1810))
- **Medical codes and graphs:**
  - `pyhealth.medcode.omop` (`OMOPVocabulary`, `OMOPConditionHierarchy`,
    `ICDToSNOMEDMapper`).
  - `AncestorRollupProcessor` and `build_keep_omop_ancestor_rollup`, which roll codes up
    to ancestors in a medical hierarchy. ([#1803](https://github.com/sunlabuiuc/PyHealth/pull/1803))
  - `pyhealth.graph.cooccurrence.build_cooccurrence`. ([#1709](https://github.com/sunlabuiuc/PyHealth/pull/1709), [#1707](https://github.com/sunlabuiuc/PyHealth/pull/1707))
- **Benchmark checks** (`pyhealth.benchmarks`):
  - `check_task` looks for leakage: inputs from after the prediction time, patients in
    more than one split, and processors fitted outside the training part. ([#1885](https://github.com/sunlabuiuc/PyHealth/pull/1885))
  - `LabelEfficiencySplit` and `LabelEfficiencyBenchmark` train on 1% to 100% of the
    training patients, with the validation and test parts unchanged. ([#1889](https://github.com/sunlabuiuc/PyHealth/pull/1889))
- **AutoImprove and benchmarks:** see Highlights. Safeguards flag runs that don't beat
  chance and folds with too few events. ([#1564](https://github.com/sunlabuiuc/PyHealth/pull/1564), [#1565](https://github.com/sunlabuiuc/PyHealth/pull/1565), [#1566](https://github.com/sunlabuiuc/PyHealth/pull/1566), [#1567](https://github.com/sunlabuiuc/PyHealth/pull/1567), [#1464](https://github.com/sunlabuiuc/PyHealth/pull/1464), [#1523](https://github.com/sunlabuiuc/PyHealth/pull/1523),
  [#1778](https://github.com/sunlabuiuc/PyHealth/pull/1778))

### Fixes

- **Datasets:**
  - An interrupted build could leave a partial event table that later runs reused.
    ([#1366](https://github.com/sunlabuiuc/PyHealth/pull/1366))
  - TUAB recordings missing a montage electrode are skipped instead of stopping
    `set_task`. ([#1474](https://github.com/sunlabuiuc/PyHealth/pull/1474))
  - Float resample rates work in the TUH tasks. ([#1600](https://github.com/sunlabuiuc/PyHealth/pull/1600))
  - SHHS sleep staging always failed. ([#1288](https://github.com/sunlabuiuc/PyHealth/pull/1288), [#1290](https://github.com/sunlabuiuc/PyHealth/pull/1290))
  - PhysioNet 2012 tasks read the `-1` missing-value marker as a measurement. ([#1842](https://github.com/sunlabuiuc/PyHealth/pull/1842))
  - `Patient.get_events` dropped the sub-millisecond part of `start` and `end`. ([#1830](https://github.com/sunlabuiuc/PyHealth/pull/1830))
  - `InHospitalMortalityMIMIC4` works with Polars 2.x. ([#1861](https://github.com/sunlabuiuc/PyHealth/pull/1861))
  - Epoch exporters leaked one file per epoch. ([#1764](https://github.com/sunlabuiuc/PyHealth/pull/1764), [#1241](https://github.com/sunlabuiuc/PyHealth/pull/1241))
  - Downloads of PhysioNet 2012 and the Synthea JAR time out instead of hanging, and
    ChestX-ray14 checksums are computed in chunks. ([#1759](https://github.com/sunlabuiuc/PyHealth/pull/1759), [#1763](https://github.com/sunlabuiuc/PyHealth/pull/1763), [#1758](https://github.com/sunlabuiuc/PyHealth/pull/1758))
- **Models:**
  - MICRON with diagnosis and procedure lists of different lengths. ([#1234](https://github.com/sunlabuiuc/PyHealth/pull/1234))
  - CNN on a batch of one. ([#1235](https://github.com/sunlabuiuc/PyHealth/pull/1235))
  - StageAttentionNet relevance on flat sequences. ([#1583](https://github.com/sunlabuiuc/PyHealth/pull/1583), [#1765](https://github.com/sunlabuiuc/PyHealth/pull/1765))
  - XGBoost shuffle warning. ([#1313](https://github.com/sunlabuiuc/PyHealth/pull/1313))
  - HistogramBinning and TemperatureScaling at inference without labels. ([#1768](https://github.com/sunlabuiuc/PyHealth/pull/1768), [#1769](https://github.com/sunlabuiuc/PyHealth/pull/1769))
  - DDI metrics now read each model's own matrix instead of a shared file. ([#1374](https://github.com/sunlabuiuc/PyHealth/pull/1374))
- **Processors and metrics:**
  - `multi_hot` inputs skip codes not seen in training instead of raising `KeyError`.
    ([#1863](https://github.com/sunlabuiuc/PyHealth/pull/1863))
  - Vocabulary edits left a stale next index. ([#1271](https://github.com/sunlabuiuc/PyHealth/pull/1271))
  - `"ddi"` overwrote the predictions used by later metrics. ([#1243](https://github.com/sunlabuiuc/PyHealth/pull/1243))
  - KL divergence on integer arrays. ([#1348](https://github.com/sunlabuiuc/PyHealth/pull/1348))
  - A `SyntaxWarning` on import. ([#1249](https://github.com/sunlabuiuc/PyHealth/pull/1249))
  - Empty batches in `Tokenizer`. ([#1738](https://github.com/sunlabuiuc/PyHealth/pull/1738))
  - The OpenAI embedding retriever needs `OPENAI_API_KEY` only when used. ([#1770](https://github.com/sunlabuiuc/PyHealth/pull/1770))
  - `Scorer` crashed when a package was missing. ([#1756](https://github.com/sunlabuiuc/PyHealth/pull/1756))
  - Bare `except:` clauses now catch specific errors. ([#1174](https://github.com/sunlabuiuc/PyHealth/pull/1174))

### Docs and examples

- **Tutorials:** the 2.1 Colab series and Tutorial 09 (AutoImprove). ([#1312](https://github.com/sunlabuiuc/PyHealth/pull/1312), [#1311](https://github.com/sunlabuiuc/PyHealth/pull/1311), [#1367](https://github.com/sunlabuiuc/PyHealth/pull/1367),
  [#1621](https://github.com/sunlabuiuc/PyHealth/pull/1621), [#1778](https://github.com/sunlabuiuc/PyHealth/pull/1778))
- **Examples:** about 140 examples updated for current PyHealth, outdated ones
  archived, and an examples index added. ([#1479](https://github.com/sunlabuiuc/PyHealth/pull/1479), [#1480](https://github.com/sunlabuiuc/PyHealth/pull/1480), [#1481](https://github.com/sunlabuiuc/PyHealth/pull/1481), [#1482](https://github.com/sunlabuiuc/PyHealth/pull/1482), [#1483](https://github.com/sunlabuiuc/PyHealth/pull/1483))
- **New examples:** YAIB, SurvivalMDN, ProtoECGNet, LaBraM and HeartLang. ([#1354](https://github.com/sunlabuiuc/PyHealth/pull/1354), [#1444](https://github.com/sunlabuiuc/PyHealth/pull/1444),
  [#1525](https://github.com/sunlabuiuc/PyHealth/pull/1525), [#1805](https://github.com/sunlabuiuc/PyHealth/pull/1805), [#1381](https://github.com/sunlabuiuc/PyHealth/pull/1381))
- **Dataset and task docs:** every dataset page says where to get the data, and every
  task says which datasets it works with. ([#1456](https://github.com/sunlabuiuc/PyHealth/pull/1456), [#1548](https://github.com/sunlabuiuc/PyHealth/pull/1548), [#1604](https://github.com/sunlabuiuc/PyHealth/pull/1604), [#1838](https://github.com/sunlabuiuc/PyHealth/pull/1838), [#1840](https://github.com/sunlabuiuc/PyHealth/pull/1840),
  [#1845](https://github.com/sunlabuiuc/PyHealth/pull/1845), [#1892](https://github.com/sunlabuiuc/PyHealth/pull/1892))
- **Patient splits:** how to audit a custom split for patient overlap. ([#1820](https://github.com/sunlabuiuc/PyHealth/pull/1820))
- **Reference:** a processor/model compatibility table ([#1829](https://github.com/sunlabuiuc/PyHealth/pull/1829)), the task cache key explained,
  constructor docstrings rendered, and docstring examples fixed. ([#1432](https://github.com/sunlabuiuc/PyHealth/pull/1432), [#1439](https://github.com/sunlabuiuc/PyHealth/pull/1439), [#1484](https://github.com/sunlabuiuc/PyHealth/pull/1484),
  [#1163](https://github.com/sunlabuiuc/PyHealth/pull/1163), [#1341](https://github.com/sunlabuiuc/PyHealth/pull/1341), [#1360](https://github.com/sunlabuiuc/PyHealth/pull/1360), [#1349](https://github.com/sunlabuiuc/PyHealth/pull/1349), [#1448](https://github.com/sunlabuiuc/PyHealth/pull/1448), [#1450](https://github.com/sunlabuiuc/PyHealth/pull/1450))
- **Read the Docs** builds again, about 9× faster. ([#1545](https://github.com/sunlabuiuc/PyHealth/pull/1545), [#1798](https://github.com/sunlabuiuc/PyHealth/pull/1798))
- **README and PyPI page:** a rewritten README, `CITATION.cff`, and a new PyPI
  description, keywords, classifiers and project URLs. ([#1342](https://github.com/sunlabuiuc/PyHealth/pull/1342), [#1322](https://github.com/sunlabuiuc/PyHealth/pull/1322), [#1328](https://github.com/sunlabuiuc/PyHealth/pull/1328), [#1556](https://github.com/sunlabuiuc/PyHealth/pull/1556))

### Infrastructure

- **Reviews:** AI review on request with `/review`, plus a `/merge` command. ([#1308](https://github.com/sunlabuiuc/PyHealth/pull/1308),
  [#1334](https://github.com/sunlabuiuc/PyHealth/pull/1334), [#1365](https://github.com/sunlabuiuc/PyHealth/pull/1365), [#1419](https://github.com/sunlabuiuc/PyHealth/pull/1419), [#1452](https://github.com/sunlabuiuc/PyHealth/pull/1452))
- **Contribution checks:** narrower PR contribution rules. ([#1307](https://github.com/sunlabuiuc/PyHealth/pull/1307), [#1625](https://github.com/sunlabuiuc/PyHealth/pull/1625), [#1626](https://github.com/sunlabuiuc/PyHealth/pull/1626))
- **Bounties:** a bounty list with an auto-updated board, and research bounties for the
  PyHealth Research Initiative. ([#1488](https://github.com/sunlabuiuc/PyHealth/pull/1488), [#1497](https://github.com/sunlabuiuc/PyHealth/pull/1497), [#1532](https://github.com/sunlabuiuc/PyHealth/pull/1532), [#1867](https://github.com/sunlabuiuc/PyHealth/pull/1867), [#1868](https://github.com/sunlabuiuc/PyHealth/pull/1868), [#1874](https://github.com/sunlabuiuc/PyHealth/pull/1874))
- **Faster CI:** a pull request runs only the tests it can affect, and coverage still
  covers the whole repository. `make testaffected` runs the same selection locally.
  ([#1588](https://github.com/sunlabuiuc/PyHealth/pull/1588))
- **Tests:** `pixi.lock` re-locked, five test files that CI never collected now run, and
  tests skip when Java or `wfdb` is unusable. ([#1276](https://github.com/sunlabuiuc/PyHealth/pull/1276), [#1447](https://github.com/sunlabuiuc/PyHealth/pull/1447), [#1850](https://github.com/sunlabuiuc/PyHealth/pull/1850), [#1839](https://github.com/sunlabuiuc/PyHealth/pull/1839),
  [#1841](https://github.com/sunlabuiuc/PyHealth/pull/1841))
- Not user-facing: the 2.1.0 release commit ([#1306](https://github.com/sunlabuiuc/PyHealth/pull/1306)), type hints ([#1493](https://github.com/sunlabuiuc/PyHealth/pull/1493)), a MedMod file
  header ([#1652](https://github.com/sunlabuiuc/PyHealth/pull/1652)), and a NutriSighT label helper with no public API yet ([#1784](https://github.com/sunlabuiuc/PyHealth/pull/1784)).

- **Polars 2.2 replaces Dask.** Event table building now runs on Polars 2.2
  (`polars~=2.2.0`) using streaming `LazyFrame` execution instead of Dask, and
  `dask[complete]` has been removed from dependencies. Users pinned to Polars
  1.x will need to upgrade to Polars 2.2.
- **`num_workers` and build parallelism.** `BaseDataset(num_workers=...)` now
  controls only `set_task()` multiprocessing workers; it no longer controls
  event-table build parallelism. Event-table building uses Polars's thread
  pool, which can be capped before importing `pyhealth` or `polars` via
  `POLARS_MAX_THREADS` (for example, `POLARS_MAX_THREADS=4` to limit peak
  memory on large datasets).
- **`load_data()` and `load_table()` return `pl.LazyFrame`.**
  `BaseDataset.load_data()`, `BaseDataset.load_table()`, and all dataset
  subclass overrides now return a Polars `LazyFrame` instead of a Dask
  `DataFrame`. Subclasses or user code that called `.compute()` or used
  pandas/Dask APIs on these frames must migrate to Polars `LazyFrame` methods
  (for example, `.collect()` instead of `.compute()`). Custom `preprocess_*`
  hooks continue to receive a `narwhals` `LazyFrame` (`nw.LazyFrame`), now
  backed by Polars instead of Dask.
- **`NestedFloatsProcessor` and `DeepNestedFloatsProcessor` forward fill no
  longer copies values across features.** With `forward_fill=True` (the
  default), a missing value was filled first from earlier visits of the same
  feature, then — if no earlier visit had that feature — from the last value
  to its left *within the same visit*. For fixed-width feature vectors (e.g.
  `MultimodalMortalityPredictionMIMIC4`'s lab values) that put one
  measurement's value into another's slot: a missing potassium was filled
  with the neighbouring sodium. The within-visit pass is removed: a missing
  value now falls back to `0.0` when no earlier visit has that feature, as
  with `forward_fill=False`, and padding positions likewise become `0.0`
  instead of repeating the visit's last value. This changes model inputs for
  affected samples and may change published metrics. Processed caches built
  with the old behaviour are rebuilt automatically: both processors now
  carry `_forward_fill_version = 2`, which is part of the cache key.
  Processors pickled before this change lack that attribute; unpickling them
  now defaults `_forward_fill_version` to `1` via `__setstate__`, so their
  `vars()`-based cache key differs from new processors and they do not
  silently reuse stale cross-feature-filled caches.


## 2.1.0 — 2026-10-16

A minor release focused on making PyHealth results trustworthy: leakage-free
preprocessing with split-aware `set_task`, reproducible training, calibration metrics
with patient-level confidence intervals, and a large set of cache and data-handling
fixes. It also adds an XGBoost model with exact TreeSHAP, Synthea synthetic-patient
generation, ICD-9 ↔ ICD-10 translation, and a new nine-notebook tutorial series.

Most 2.0.2 code runs unchanged, but read **Upgrading from 2.0.2** below: dependency
floors moved (notably `torch>=2.10`), the EHR-generation tasks were reorganised,
and a few behaviours changed on purpose.

### Upgrading from 2.0.2

- **Dependencies.** `torch>=2.10`, `pyarrow>=23.0.1`, `dask[complete]>=2026.1.0` and
  `litdata>=0.2.64,<0.2.68` are now required; numpy, pandas, pydantic, scikit-learn and
  narwhals use bounded ranges instead of `~=` pins, so installs on Google Colab no
  longer downgrade preloaded packages. `urllib3` is no longer a dependency, and
  `icd-mappings` is new. ([#1254](https://github.com/sunlabuiuc/PyHealth/pull/1254),
  [#1287](https://github.com/sunlabuiuc/PyHealth/pull/1287),
  [#1273](https://github.com/sunlabuiuc/PyHealth/pull/1273),
  [#1257](https://github.com/sunlabuiuc/PyHealth/pull/1257))
- **EHR-generation tasks.** The `EHRGeneration` base class is gone. There are now
  six tasks, one per encoding and dataset:
  `EHRGenerationMIMIC3/4` (per-visit multi-hot, for HALO),
  `EHRSequenceGenerationMIMIC3/4` (per-visit code indices, for GPT-2 and PromptEHR) and
  `EHRCodeSetGenerationMIMIC3/4` (one code set per patient, for MedGAN and CorGAN).
  `EHRGenerationMIMIC3/4` now emit `nested_multihot` instead of `nested_sequence`
  rows; GPT-2 and PromptEHR users should switch to `EHRSequenceGenerationMIMIC3/4`.
  ([#1233](https://github.com/sunlabuiuc/PyHealth/pull/1233))
- **Missing `Event` timestamps are `None`.** `Event` used to substitute
  `datetime.now()` for a missing timestamp (e.g. MIMIC `patients`, eICU tables), which
  sorted before every real event and silently passed time-window filters. Code that
  relied on a non-null timestamp must handle `None`. ([#1247](https://github.com/sunlabuiuc/PyHealth/pull/1247))
- **Caches rebuild once.** The dataset cache key now covers the YAML config and the
  source files' size and mtime, and the processed-sample cache key covers the new
  storage format, so existing caches are rebuilt on first use. Old cache folders are
  left in place and can be deleted. ([#1265](https://github.com/sunlabuiuc/PyHealth/pull/1265),
  [#1277](https://github.com/sunlabuiuc/PyHealth/pull/1277))
- **Shuffle orders differ from 2.0.2.** Dataloaders now draw shuffles from a seeded
  per-loader generator, and patient-level splitters sort patient IDs before shuffling.
  Runs are reproducible from here on, but the same seed selects different batches and
  splits than it did in 2.0.2. ([#1280](https://github.com/sunlabuiuc/PyHealth/pull/1280),
  [#1286](https://github.com/sunlabuiuc/PyHealth/pull/1286))
- **Logging.** The `pyhealth` logger no longer propagates to the root logger, so each
  message prints once in Jupyter and Colab. To route PyHealth messages through your own
  root configuration, remove `pyhealth.handler` and re-enable propagation. ([#1285](https://github.com/sunlabuiuc/PyHealth/pull/1285))
- **Default cache warning.** Building a dataset without `cache_dir` now logs a
  warning naming the user cache folder it writes to; set
  `PYHEALTH_REQUIRE_CACHE_DIR=1` to make it an error. ([#1264](https://github.com/sunlabuiuc/PyHealth/pull/1264))
- The unmaintained 2023 `chat-assistant/` demo was removed (it remains in git
  history). ([#1252](https://github.com/sunlabuiuc/PyHealth/pull/1252))

### Highlights

- **Split-aware preprocessing** — `dataset.set_task(task, split=PatientSplit(...))`
  fits every processor (vocabularies and any learned statistics) on the training
  patients only and returns `(train, val, test)` views of one processed cache.
  `PatientSplit` accepts two or more ratios, and custom splits implement the new
  `Split` interface. Processors that learn statistics warn when fitted on all
  samples. ([#1273](https://github.com/sunlabuiuc/PyHealth/pull/1273))
- **Reproducible training** — `get_dataloader(..., seed=None)` gives each loader its
  own seeded, per-epoch shuffle on both the in-memory and disk backends, so
  `torch.manual_seed` alone makes runs repeatable. `pyhealth.utils.preserve_rng_state()`
  is new; `set_task`, dataset creation and interpretability methods no longer
  touch global RNG state, and importing `pyhealth.models` no longer reseeds numpy
  and torch. `Trainer.train` restores the best epoch even with logging off
  (`keep_best_in_memory`). ([#1280](https://github.com/sunlabuiuc/PyHealth/pull/1280))
- **Calibration and confidence intervals** — `binary_metrics_fn` adds `brier`,
  `oe_ratio`, `calibration_slope` and `calibration_intercept`; the new
  `pyhealth.metrics.bootstrap` module provides `bootstrap_ci` and
  `paired_bootstrap_diff`, with `groups=` for patient-clustered resampling.
  ([#1268](https://github.com/sunlabuiuc/PyHealth/pull/1268))
- **Imbalanced outcomes** — `BaseModel.set_pos_weight(...)` takes a number, a
  per-label list, or `"balanced"` computed from a training dataset, and applies to
  every model that uses the default binary/multilabel loss. ([#1267](https://github.com/sunlabuiuc/PyHealth/pull/1267))

### New models and generators

- **`XGBoostModel`** — gradient-boosted trees for binary, multiclass, multilabel and
  regression tasks, fit with `model.fit(train, val=None)` and evaluated through the
  usual `Trainer`. Supports tensor, timeseries, multi-hot and nested multi-hot
  inputs (and bag-of-codes for code sequences), `scale_pos_weight`, early stopping,
  and exact TreeSHAP through `explain()` and the new
  `pyhealth.interpret.methods.TreeSHAP`. Install with `pip install "pyhealth[xgboost]"`.
  ([#1278](https://github.com/sunlabuiuc/PyHealth/pull/1278))
- **Synthea** — `pyhealth.models.Synthea` runs the Synthea synthetic-patient
  generator (Java 17+ required; the JAR is downloaded and cached), and
  `SyntheaCSVDataset` loads its CSV output. ([#1244](https://github.com/sunlabuiuc/PyHealth/pull/1244))
- **HALO** — visit encoding is now vectorised, removing a per-code Python loop that
  took ~85% of a training step on GPU. ([#1233](https://github.com/sunlabuiuc/PyHealth/pull/1233))

### New processors and medical codes

- **`NestedMultiHotProcessor`** (`"nested_multihot"`) — one multi-hot row per visit,
  sized by the vocabulary rather than by the longest visit (8.6× smaller per patient
  on eICU). ([#1233](https://github.com/sunlabuiuc/PyHealth/pull/1233))
- **ICD-9 ↔ ICD-10 translation and grouper vocabularies** — `CrossMap` gains an
  `icd-mappings` backend for pairs PyHealth hosts no table for (ICD-9 ↔ ICD-10,
  CCSR, chapters and blocks, chronic-condition indicators, and more). Existing
  mappings such as ICD9CM→CCSCM are unchanged. ICD-9 ↔ ICD-10 is a primary-mapping
  approximation of the GEMs, reported through a warning and
  `CrossMap.unmapped_codes`. `CrossMap` also downloads vocabulary tables only when
  they are used. ([#1257](https://github.com/sunlabuiuc/PyHealth/pull/1257))
- `TensorProcessor.size()` now returns the fitted feature width, and embeddings are
  sized from already-processed samples instead of re-running `process()`.
  ([#1262](https://github.com/sunlabuiuc/PyHealth/pull/1262))

### Fixes

**Data leakage and label correctness**

- `MultimodalMortalityPredictionMIMIC4` used chest X-rays from after the prediction
  time; X-rays are now limited to those available by the last included admission's
  discharge. ([#1229](https://github.com/sunlabuiuc/PyHealth/pull/1229))
- `T1DDKAPredictionMIMIC4` counted DKA events recorded before a separate T1DM
  diagnosis; those patients are now excluded. ([#1230](https://github.com/sunlabuiuc/PyHealth/pull/1230))
- With more than 10 workers, `set_task` merged worker indexes in string order
  (0, 1, 10, 11, …), so `patient_to_index` pointed at other patients' samples and
  patient-level splits shared patients (on full MIMIC-IV with 32 workers, ~3.6k
  patients appeared in both train and val). Fixed by requiring `litdata>=0.2.64`.
  **Caches built with more than 10 workers before this release keep the wrong order;
  delete and rebuild them.** ([#1273](https://github.com/sunlabuiuc/PyHealth/pull/1273))
- Supplying pre-fitted processors for some fields left the other fields without a
  processor, so raw values reached the model; missing processors are now fitted.
  ([#1273](https://github.com/sunlabuiuc/PyHealth/pull/1273))

**Datasets, caching and samples**

- Rewriting a source file or editing a dataset's YAML config silently reused the
  stale cached event table. ([#1265](https://github.com/sunlabuiuc/PyHealth/pull/1265))
- Sample fields whose length or shape varies between samples (notes, measurement
  times, `None` mixed with lists) failed, were truncated, or were misread on the
  disk-backed cache. Non-tensor fields are now stored as one opaque value per sample.
  ([#1277](https://github.com/sunlabuiuc/PyHealth/pull/1277))
- Nested sequence and float processors now truncate visits longer than the fitted
  width (with a one-time warning) instead of producing ragged batches.
  ([#1263](https://github.com/sunlabuiuc/PyHealth/pull/1263))
- `Event` objects could not be copied or unpickled (`RecursionError`), so a sample
  containing one was written to the cache but crashed when read back. ([#1247](https://github.com/sunlabuiuc/PyHealth/pull/1247))
- Every dataset build leaked three file descriptors through dask's dashboard,
  eventually failing with "Too many open files" on macOS. ([#1245](https://github.com/sunlabuiuc/PyHealth/pull/1245))
- Downloads are now atomic with a timeout: an interrupted download no longer leaves
  a truncated file that later runs reuse, and a stalled server no longer hangs.
  medcode JSON downloads no longer re-download on every call. ChestX-ray14 extraction
  rejects unsafe archive members. ([#1255](https://github.com/sunlabuiuc/PyHealth/pull/1255))
- `split_by_patient`, `split_by_patient_conformal` and the TUH patient splitters
  picked different patients for the same seed depending on sample order.
  ([#1286](https://github.com/sunlabuiuc/PyHealth/pull/1286))
- `create_sample_dataset(in_memory=False)` could leave helper processes running
  after an error and hang at exit; it now writes in-process. The in-memory dataset
  no longer yields every sample once per dataloader worker. ([#1277](https://github.com/sunlabuiuc/PyHealth/pull/1277),
  [#1280](https://github.com/sunlabuiuc/PyHealth/pull/1280))

**Models**

- `model.mode` was overwritten with the raw schema entry in 16 models, so processor
  class or tuple `output_schema` forms crashed `Trainer.evaluate`, calibration and
  `Agent`. `BaseModel.mode` is now a property that always resolves to a mode string.
  ([#1246](https://github.com/sunlabuiuc/PyHealth/pull/1246), fixes [#914](https://github.com/sunlabuiuc/PyHealth/issues/914))
- GRASP never built its similar-patient graph, falling back to an identity
  adjacency; the kNN cluster graph now works with self-connections. ([#1194](https://github.com/sunlabuiuc/PyHealth/pull/1194))
- `TransformerDeID` ignored its configured feature and label keys. ([#1224](https://github.com/sunlabuiuc/PyHealth/pull/1224))

**Metrics and interpretability**

- Removal-based interpretability metrics (comprehensiveness, sufficiency) crashed
  for every model with integer code-sequence inputs; removed codes are now set to the
  padding id. ([#1284](https://github.com/sunlabuiuc/PyHealth/pull/1284))
- Ranking metrics used a bare `except`. ([#1237](https://github.com/sunlabuiuc/PyHealth/pull/1237))

### Docs and examples

- A nine-notebook tutorial series under `examples/tutorials/series/`, from a first
  model through datasets, tasks, training and evaluation, model choice,
  interpretation, medical codes, clinical text, and contributing. Each notebook runs
  on CPU in Colab. ([#1281](https://github.com/sunlabuiuc/PyHealth/pull/1281))
- New docs sections and runnable examples covering reproducible runs, shuffling,
  split-aware `set_task`, reusing fitted processors, imbalanced outcomes,
  calibration and bootstrap CIs, cache behaviour, identified data, logging setup,
  and custom tensor processors.
- Fixed the GAMENet drug-recommendation example; `minimal_legacy_*.py` scripts are
  labelled as PyHealth 1.1.6-only. ([#1206](https://github.com/sunlabuiuc/PyHealth/pull/1206))

### Infrastructure and security

- `SECURITY.md` describes private vulnerability reporting and the trust model
  (pickle-based caches and checkpoints must come from trusted sources). Workflows
  declare least-privilege token permissions. ([#1253](https://github.com/sunlabuiuc/PyHealth/pull/1253))
- Dependency floors were raised past known CVEs in torch, pyarrow, dask and urllib3;
  pip-audit reports no known vulnerabilities on a fresh install. ([#1254](https://github.com/sunlabuiuc/PyHealth/pull/1254))
- CI reports test coverage. ([#1299](https://github.com/sunlabuiuc/PyHealth/pull/1299))
- Tests find their resources relative to the test file, and a flaky ATC-3 ordering
  assertion is now order-insensitive. ([#1292](https://github.com/sunlabuiuc/PyHealth/pull/1292),
  [#1261](https://github.com/sunlabuiuc/PyHealth/pull/1261))

**Full Changelog**: https://github.com/sunlabuiuc/PyHealth/compare/v2.0.2...v2.1.0

## 2.0.2 — 2026-09-02

The first release since 2.0.1 (2026-03-30). It adds four datasets, a synthetic-EHR
generation and evaluation stack, several new models and interpretability methods, and
a large batch of correctness fixes across models, tasks, metrics, and calibration.
No public API was removed or renamed — 2.0.1 code continues to work unchanged.

### New datasets

- **MEDS** — `MEDSDataset` plus a typed Parquet scan path on `BaseDataset`. `.parquet`
  / `.pq` files, globs, and directories now route through a typed `_scan_parquet`
  scanner, with a datetime fast path that skips the string round-trip. Includes the
  `in_hospital_mortality_meds` task. ([#1179](https://github.com/sunlabuiuc/PyHealth/pull/1179))
- **FHIR** — a full FHIR pipeline under `pyhealth/datasets/fhir/`, including a
  MIMIC-IV-on-FHIR dataset. ([#1155](https://github.com/sunlabuiuc/PyHealth/pull/1155))
- **EEGBCI** — dataset, helper functions, and tasks. ([#1177](https://github.com/sunlabuiuc/PyHealth/pull/1177))
- **PhysioNet De-Identification** — dataset, NER task (`deid_ner`), and the
  `TransformerDeID` model. ([#981](https://github.com/sunlabuiuc/PyHealth/pull/981))

### New models

- **MedFuse** — multi-modal fusion of EHR time series with chest X-rays. ([#1003](https://github.com/sunlabuiuc/PyHealth/pull/1003))
- **Synthetic EHR generators** — `pyhealth/models/generators/`: HALO, MedGAN, CorGAN,
  PromptEHR, and a GPT-2 generator, with the `generate_ehr` task. ([#1148](https://github.com/sunlabuiuc/PyHealth/pull/1148))
- **CaliForest** — calibrated random forest; requires an explicit `fit` before
  inference. ([#999](https://github.com/sunlabuiuc/PyHealth/pull/999))
- **GRASP** — migrated from the 1.x API to 2.0, with `static_key` support for
  demographic features. ([#905](https://github.com/sunlabuiuc/PyHealth/pull/905))

### New tasks and metrics

- **`DrugRecommendationOMOP`** — a class-based OMOP drug recommendation task. ([#1203](https://github.com/sunlabuiuc/PyHealth/pull/1203))
- **Generative evaluation metrics** — `pyhealth/metrics/generative/` scores synthetic
  EHR data on privacy (NNAAR, membership inference, discriminator privacy), utility,
  and statistical fidelity. ([#1148](https://github.com/sunlabuiuc/PyHealth/pull/1148))
- **Attention rollout** — interpretability method of Abnar & Zuidema (2020). ([#1158](https://github.com/sunlabuiuc/PyHealth/pull/1158))
- **Conformal prediction** — real Adaptive Prediction Sets (Romano, Sesia & Candès
  2020) in the new `pyhealth/calib/predictionset/scores.py`, with a dynamic
  `score_type` on conformal methods ([#1189](https://github.com/sunlabuiuc/PyHealth/pull/1189)),
  plus additional conformal methods and example scripts ([#942](https://github.com/sunlabuiuc/PyHealth/pull/942)).

### Restored from 1.x

- **`code_mapping`** — `SequenceProcessor` accepts an optional `code_mapping` that
  collapses granular codes into grouped vocabularies (ICD9CM→CCSCM, ICD9PROC→CCSPROC,
  NDC→ATC) before building the embedding table, and `BaseTask.__init__` accepts it
  directly so schemas no longer have to be patched by hand. Closes the functional gap
  left by the 1.x→2.0 rewrite. ([#905](https://github.com/sunlabuiuc/PyHealth/pull/905), ref [#535](https://github.com/sunlabuiuc/PyHealth/issues/535))

### Fixes

**Data leakage and label correctness**

- StageNet MIMIC-IV mortality/LOS tasks leaked post-outcome information: diagnosis and
  procedure codes are timestamped at `dischtime`, so for the admission being predicted
  they are only known at or after the outcome, and labs were pulled through
  discharge/death. Those codes are now excluded for that admission and its labs capped
  to the first 48 hours. ([#1205](https://github.com/sunlabuiuc/PyHealth/pull/1205))
- `drug_recommendation_omop_fn` never excluded the current visit's own drugs from
  `drugs_all`, making the last history entry identical to the prediction target. ([#1203](https://github.com/sunlabuiuc/PyHealth/pull/1203))
- Drug tasks extracted `event.drug` (drug *names*, e.g. "Aspirin"), which produce zero
  matches in the NDC→ATC CrossMap; they now extract `event.ndc`. ([#905](https://github.com/sunlabuiuc/PyHealth/pull/905))
- Drug recommendation NDC/ATC3 code handling and padding behaviour. ([#1138](https://github.com/sunlabuiuc/PyHealth/pull/1138))

**Models**

- `CNN` crashed on 1-D tensor and multi-hot inputs: `forward` hardcoded a 3-D
  expectation for `spatial_dim=1`, but `MultiHotProcessor` and 1-D `TensorProcessor`
  inputs embed to `[batch, embedding_dim]` with no sequence axis. Now treated as a
  length-1 sequence. ([#1208](https://github.com/sunlabuiuc/PyHealth/pull/1208))
- `TCN` crashed on tuple-schema features by passing raw kwargs (including
  `StageNetProcessor`'s `(time, value)` tuples) to the embedding model; it now unwraps
  the `value` tensor first, like its sibling sequence models. ([#1212](https://github.com/sunlabuiuc/PyHealth/pull/1212))
- `BIOT` hardcoded `nn.Embedding(n_channels, 256)` for channel tokens, crashing for
  any `emb_size != 256`. ([#1213](https://github.com/sunlabuiuc/PyHealth/pull/1213))
- `MoleRec`'s no-SMILES fallback predictor was created lazily inside `forward`, so an
  optimizer built from `model.parameters()` beforehand never saw its parameters and it
  never trained. It is now created in `__init__`. ([#1214](https://github.com/sunlabuiuc/PyHealth/pull/1214))
- `SdohClassifier` was an `nn.Module` decorated with `@dataclass`, whose generated
  `__init__` never called `nn.Module.__init__`, leaving the module without
  `_parameters`/`_modules` and unusable in torch. ([#1209](https://github.com/sunlabuiuc/PyHealth/pull/1209))
- `SinusoidalTimeEmbedding` divided frequency indices by `half - 1`, so `dim=2` gave
  0/0 and every embedding was NaN. Clamped to at least 1. ([#1216](https://github.com/sunlabuiuc/PyHealth/pull/1216))
- Sparsemax in `AdaCare`. ([#1139](https://github.com/sunlabuiuc/PyHealth/pull/1139))
- `RNNLayer` and `ConCare` crashed on zero-length sequences and on `batch_size=1`;
  `GRASP` collapsed its hidden state at `batch_size=1` and raised when
  `cluster_num > batch_size`. ([#905](https://github.com/sunlabuiuc/PyHealth/pull/905))
- MedLink: `collate_fn` built output keys from only the first sample in a batch, so a
  batch mixing samples with and without a mined hard negative (`s_n`) either raised
  `KeyError` or silently produced a misaligned list; keys are now unioned across the
  batch. ([#1222](https://github.com/sunlabuiuc/PyHealth/pull/1222))
- MedLink BM25 hard-negative mining did not preserve all positives. ([#1195](https://github.com/sunlabuiuc/PyHealth/pull/1195))

**Datasets and tasks**

- Patient merging crashed on tables with null `patient_id`. ([#1193](https://github.com/sunlabuiuc/PyHealth/pull/1193))
- `SampleDataset` subset mappings were wrong. ([#1211](https://github.com/sunlabuiuc/PyHealth/pull/1211))
- `PatientLinkageMIMIC3Task`'s `input_schema` named `"integer"`/`"string"`/
  `"datetime"` processors, none of which are registered, so `set_task()` failed
  immediately with `ValueError: Unknown processor`. ([#1204](https://github.com/sunlabuiuc/PyHealth/pull/1204))

**Metrics, calibration, and interpretability**

- `ece_confidence_binary` indexed `prob[:, 0]`/`label[:, 0]`, requiring 2-D arrays,
  but its only caller passes 1-D positive-class probabilities and 1-D 0/1 labels — so
  `ECE` and `ECE_adapt` always raised `IndexError` on binary tasks. ([#1215](https://github.com/sunlabuiuc/PyHealth/pull/1215))
- `disparate_impact` and `statistical_parity_difference` returned `nan` for empty
  subgroups instead of raising: the rate was a numpy 0/0, and since `nan == 0` is
  always `False` the existing zero guard never caught it (and only ever checked the
  unprotected group). ([#1199](https://github.com/sunlabuiuc/PyHealth/pull/1199))
- `fairness_metrics_fn` was commented out of `pyhealth.metrics`; re-enabled and added
  to `__all__`. ([#1200](https://github.com/sunlabuiuc/PyHealth/pull/1200))
- Removal-based interpretability metrics aliased `original_class_probs` to `y_probs`
  and negated negative-class entries in place, flipping the sign on every iteration of
  the percentage loop — a sample's score depended on where its percentage sat in the
  list. ([#1196](https://github.com/sunlabuiuc/PyHealth/pull/1196))
- Interpretability `target_class_idx` handling, argument naming, and sample-class
  filtering. ([#926](https://github.com/sunlabuiuc/PyHealth/pull/926))
- SCRIB: the overall-risk loss squared the chance-ambiguity term, contradicting Eq. 2
  and Algorithm 2 of the paper and the already-correct class-specific loss in the same
  file; fixed in both the Python and Cython paths, along with a `fill_max` inference
  gap. ([#1190](https://github.com/sunlabuiuc/PyHealth/pull/1190))
- Covariate-shift conformal prediction fixes. ([#1180](https://github.com/sunlabuiuc/PyHealth/pull/1180))

**Examples and docs**

- Removed the deprecated `code_mapping`, `dev`, and `refresh_cache` arguments from
  `README.rst`, example scripts, and leaderboard utilities — the 2.0
  `MIMIC3Dataset`/`MIMIC4Dataset` no longer accept them. ([#935](https://github.com/sunlabuiuc/PyHealth/pull/935), fixes [#535](https://github.com/sunlabuiuc/PyHealth/issues/535))
- Fixed a `SyntaxError` in `examples/benchmark_perf/loc/minimal_los.py`, a missing
  `__main__` guard that hung `readmission_mimic3_fairness.py` under multiprocessing,
  and a stale `Transformer(...)` call. ([#1200](https://github.com/sunlabuiuc/PyHealth/pull/1200))
- Reinitialized the documentation tutorials lost in the UIUC purge and re-linked the
  Colab notebooks. ([#1143](https://github.com/sunlabuiuc/PyHealth/pull/1143), [#1146](https://github.com/sunlabuiuc/PyHealth/pull/1146))
- Added missing paper citations throughout the codebase. ([#1181](https://github.com/sunlabuiuc/PyHealth/pull/1181))

### Infrastructure

- CI gate enforcing the PR contribution rules for changes under `pyhealth/`
  (`tools/check_pr_rules.py`). ([#1176](https://github.com/sunlabuiuc/PyHealth/pull/1176))
- Unit tests for `RNN` and `MultimodalRNN`. ([#936](https://github.com/sunlabuiuc/PyHealth/pull/936))
- Fixed a pixi warning and the version format for the build backend. ([#917](https://github.com/sunlabuiuc/PyHealth/pull/917))
- `tools/bump_version.py` now keeps `pyhealth.__version__` in sync with
  `pyproject.toml`, rewrites only the `[project]` version line, and no longer hangs
  when bumping from a non-pre-release version.

**Full Changelog**: https://github.com/sunlabuiuc/PyHealth/compare/v2.0.1...v2.0.2
