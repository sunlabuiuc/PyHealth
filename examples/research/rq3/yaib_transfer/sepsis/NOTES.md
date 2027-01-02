# YAIBSepsis paired transfer

Move this directory as a unit. The launcher starts a fresh offline Python 3.12 process with -IBS and assertions enabled, adds the code directory, pinned PyHealth source and dependency paths, then invokes `runpy.run_path(str(entry), run_name="__main__")` on entry.py without arguments. sepsis_core.py is loaded relative to that entry. No installation or network access is needed.

## Contract

- RQ3_MIMIC and RQ3_EICU are absolute roots for the normalized MIMIC-IV 2.2 and eICU 2.0.1 table layouts. MIMIC uses hosp and icu subdirectories with the native EHR configuration. eICU uses patient, lab, vitalPeriodic, vitalAperiodic, intakeOutput, respiratoryCharting, nurseCharting, infusiondrug, medication and respiratoryCare with .csv.gz suffixes. The private staging directory aliases infusiondrug to infusionDrug for PyHealth. Local symlink support is required.
- TMPDIR is a fresh private absolute directory for native caches and links. The launcher owns scratch cleanup, isolated library caches, dependency and data verification, CPU limits, permissions and output aggregation.
- RQ3_MODE must be demo or full. The caller supplies the correct mode for the input roots. Both mode and scope propagate that value. The entry does not infer permission or dataset version from filenames.
- RQ3_OUT is an absolute, previously absent JSON file in an existing directory. Only aggregate results are written. The pairs and eicu_flow fields retain the reviewed schema, including nulls and undefined reasons. Hash metadata belongs to the launcher. The head field declares the required source revision.
- Use PyHealth 2.2.0 with the dfa5e53c transfer overlay, CPU PyTorch, Polars, NumPy, SciPy, pandas, scikit-learn and the corresponding native dataset dependencies. Stock installations may lack SepsisPartitions. The prefix check and flow counters depend on private task and transfer methods. Revalidate on any library, schema or task change.

## Interpretation and resource limits

PatientSplit uses 80/10/10 source patients at seeds 42, 1337 and 2024. Only source training fits the processors and fixed logistic baseline. Scores cover validation, source holdout and the complete opposite domain. Inputs use current and running-mean dynamic bins with valid-step masking. The native AUROC, average precision, 20-bin ECE and Brier are independently recomputed. Single-class AUROC and AP without positives remain null.

The end of a bin is the feature cutoff. Labeling and eligibility are retrospective. The two infection anchors differ, eICU uses outcome-dependent hospital selection, and observation length may depend on onset. A valid bin does not certify subsequent follow-up. Do not pool endpoints or interpret these scores as prospective performance.

Full scale is untested. Event extraction reads bounded patient groups but can rescan large tables. Both raw task cohorts, copied partitions and a key index remain resident. For N valid hours one 97-column float64 design needs 776 N bytes. Stacking can temporarily double that allocation while a preceding split, raw sequences, processor state and native caches may coexist. At ten million hours one matrix alone needs about 7.76 GB. The 100 gradient steps repeatedly traverse training data. Plan memory, private scratch and runtime separately before any authorized full run. Resource exhaustion or a failed check must abort the run. Do not silently subsample or change seeds.

## Optional interval sidecar

Use the root launcher's `--intervals` option for paired patient-cluster intervals. It creates a fresh private worker process and controls both output paths. Do not set `RQ3_INTERVALS` in the shell. The launcher checks the aggregate pairs before publishing the normalized summaries under `OUT/intervals`. Raw intermediate files are private. Discard incomplete output after a failure.

The point JSON does not change. The separate interval JSON retains the earlier aggregate shape. Its exact_E195_pairs field is null because a portable run has no historical comparator. weighted_unit_checks counts 48 comparisons of unit-multiplicity metrics or missing states against the current source and target scores. The head is the required revision. peak_rss_kib is a process measurement on Linux. No fitted parameters or individual scores are serialized.

The optional collector receives the existing frozen probability vector for each holdout and target evaluation. It excludes training and validation. For each domain, sort eligible patient IDs as strings. Draw the registry size with replacement, MIMIC then eICU, with one Random(915) stream over 2,000 replicates. Use the same multiplicity for every valid hour and stay of one patient in every seed and role. The denominator is the total weighted number of valid hours in that evaluation cell. Source membership stays fixed. Average the three paired seeds equally. For AUROC and average precision degradation is source minus target, and for ECE and Brier it is target minus source.

A failed role or seed invalidates the whole metric for that replicate. Retain the combination of reasons once per invalid draw. An incomplete original pair set suppresses all three estimates for that metric. Release linear 2.5th and 97.5th percentiles only at 1,900 or more valid draws and complete original pairing. These intervals condition on the fitted models and valid draws. They omit training uncertainty. Memory increases with valid hours across twelve test cells. Resampling uses one pair of multiplicity vectors at a time.

The native eICU Demo count remains 868. The documented Demo convention omits nurse-charted respiratory rate from coverage, whereas the native task uses it. The prior count-only reconstruction found one additional stay passing the observed-bin rule and eight exclusions under native timing, giving 875 − 8 + 1. Historical membership equivalence was not established. No task definition is changed here.

## Synthetic check

In a fresh isolated worker with the same dependencies, private writable TMPDIR and code directory on sys.path, invoke check_synthetic.py with runpy in place of entry.py. No dataset roots are needed. The test replaces extraction and the fitting slot with generated rows and fixed coefficients. It exercises the native processors, point and interval entry paths, repeated patients, masks, shared draws, score ties, missing support, threshold gates, exclusive output and rollback. Synthetic results are discarded.
