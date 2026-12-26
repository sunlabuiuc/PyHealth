# Five YAIB transfers for PyHealth RQ3

This example evaluates five retrospective tasks in both directions between MIMIC-IV and eICU. Obtain the public demo data and install the dependencies separately. The repository includes no patient records, model weights or credentials. The full-data interface remains untested. Run checks in a clean working directory and keep outputs separate from the repository.

Start with [the repository run instructions](RUN.md). They include the source version, dependency paths and a command for both public demos. For exact source verification use a separate clean reference checkout as described below.

## Offline checks before data access

Keep the two checksum files with this example. Follow [the synthetic test instructions](synthetic/README.md) to test the launcher without patient data. This check uses artificial workers and cannot validate the task models. The per-task notes describe the internal worker contract. The bundled launcher already configures the private worker environment when you pass --intervals. Leave the launcher and its environment settings unchanged.

## One-command interval option

After verifying the source and environment below, set TREE, MIMIC, EICU and a fresh OUT. Use an approved offline host with a private output parent. From this directory the opt-in command is

```sh
python3.12 -IBS run.py --mode demo --tree "$TREE" --mimic "$MIMIC" --eicu "$EICU" --out "$OUT" --intervals
```

Omit --intervals for point estimates alone. The option also works at the interface level with the separately authorized full-data arguments below. No full-data validation has been performed. The runner does not forward a shell RQ3_INTERVALS setting. It assigns a fresh absolute path to each task inside one new private stage. The native writer receives no interval path. Each task runs once, then the writer reads only aggregate points. Preflight does not launch tasks.

The optional OUT/intervals directory holds five normalized JSON files, one per task, with 32 direction-by-metric summaries across the suite. OUT/audit.json contains their SHA-256 digests under intervals. The ten native files retain their original format and seed dispersion. The runner checks both domains, all three seed pairs, score means, signed degradation, invalid counts, support and interval gates against the point reports. It discards private worker metadata. The invalid_patterns keys describe combinations for stay outcomes and sepsis, the first failed seed and role for AKI, or the first failing role for LOS. Do not pool failure categories across tasks.

The optional estimates condition on fixed fits. Within a task each of 2,000 draws uses one multiplicity per patient and domain, shared across stays, valid hours, roles and seeds. The worker uses an independent stream seeded with 915. Average the three matched seeds equally. Missing original support suppresses all three estimates. A replicate needs all three pairs for its metric. A complete original estimate with fewer than 1,900 valid draws retains the mean but no interval. Endpoints are the linear 2.5th and 97.5th percentiles of the valid draws. These are not estimates of training variability.

Use a trusted, non-shared parent on a filesystem supporting POSIX replacement of an empty directory by a sibling-tree rename. The runner validates in private storage, writes the audit last, exclusively reserves a fresh empty destination and renames the complete validated tree into place. An empty reservation is never a completed run. Require a successful exit, audit and expected file set. Do not reuse a failed output. This protocol does not guarantee power-loss durability or guard against a hostile process with the same filesystem privileges. Keep the runner, source and dependencies immutable. Checking aggregate consistency cannot authenticate an untrusted worker or independently reconstruct patient-level percentiles.

## Source and environment

Use the [#1927 source snapshot](https://github.com/sunlabuiuc/PyHealth/commit/dfa5e53c6728bce0570c1979353c87c94869f61d) with the repository dependencies, including PyTorch, polars, NumPy, pandas, scikit-learn and SciPy. Python 3.12 on Linux is required for this launcher. Earlier point-only versions included Python 3.12.13, PyHealth 2.2.0 with this patch, PyTorch 2.11.0, NumPy 2.4.4, polars 2.2.0 and scikit-learn 1.8.0. The version string alone does not establish source equivalence. Use an isolated environment with dependencies already installed. Direct import paths can be added through repeated --site options. The launcher disables Python site startup.

Use the reference revision of PyHealth specified above for the source tree. From this runner directory, check the file list and execute the synthetic matrix tests.

```sh
sha256sum -c SHA256SUMS
sha256sum -c SYNTHETIC.sha256
python3.12 -IBS matrix.py --self-test
```

Set TREE to a clean checkout of the reference commit. Verify the commit and working tree there. The bundled RUN.md also explains how to use a later checkout with identical reference files. You may keep the example in a separate checkout. The launcher independently checks the 13 submitted files and three core files. These checks do not attest every dependency.

```sh
test "$(git -C "$TREE" rev-parse HEAD)" = dfa5e53c6728bce0570c1979353c87c94869f61d
test -z "$(git -C "$TREE" status --porcelain)"
```

## Public demo

Supply the unpacked [MIMIC-IV Demo 2.2](https://physionet.org/content/mimic-iv-demo/2.2/) and [eICU-CRD Demo 2.0.1](https://physionet.org/content/eicu-crd-demo/2.0.1/) roots. Set MIMIC to the directory containing hosp and icu, EICU to the directory containing patient.csv.gz and OUT to a new directory path on a private filesystem outside the code and datasets. The parent of OUT must exist. Do not put the output under the checkout or the runner. Use exact compressed files and licenses matching demo.json. The launcher selects the listed files, resolves unambiguous eICU case aliases and stages private symlinks. No network service is required.

```sh
python3.12 -IBS run.py --mode demo --tree "$TREE" --mimic "$MIMIC" --eicu "$EICU" --out "$OUT"
```

Append --preflight for input checks only. Each task runs in a fresh CPU process. Native results are emitted only after all five tasks produce both directions and the complete seed grid passes validation. A nonzero exit or missing audit.json means incomplete. Never point a retry at an existing directory. On abnormal interruption an administrator may have to remove private scratch in a private .rq3-* directory beside OUT according to local data policies. Check the cause before any additional run.

## Maintainer run on restricted releases

Only an appropriately credentialed researcher working on approved infrastructure under the applicable data use agreements may execute this step. See [MIMIC-IV](https://physionet.org/content/mimiciv/3.1/) and [eICU-CRD](https://physionet.org/content/eicu-crd/2.0/). No data access is granted by this package. Do not send protected inputs, outputs or logs to an external service. Use local private storage, operating-system network isolation and the site's approved execution controls. Python socket restrictions and environment variables are defense in depth and cannot provide system-level isolation. Keep the output private until eligibility for sharing has been reviewed.

1. Record the authorized release versions, repository commit, package digest and software environment locally. Verify the official release checksums locally. Check field units, schema, event offsets, table case, release-specific changes and inclusion rules. The full mode checks file presence and rejects the known demo patient files. It cannot certify provenance, coverage or permission.
2. Prepare the same directory layout as demo.json for the selected compressed tables. Supply only the approved full-release paths as FULL_MIMIC and FULL_EICU. Use a new FULL_OUT. Check storage, CPU and memory first. See each task's NOTES.md. In-memory joins, repeated scans and feature matrices can be large. Resource use and label equivalence on full releases have not been verified. Stop if the computation cannot run at the intended scale. Do not substitute a convenience subsample.
3. Check input layout before enabling an actual run. No model is fit by this command.

```sh
python3.12 -IBS run.py --mode full --authorized-local-full --tree "$TREE" --mimic "$FULL_MIMIC" --eicu "$FULL_EICU" --out "$FULL_OUT" --preflight
```

4. After local approval and resource checks, the authorized maintainer can run the same command without --preflight. Restrict derived outputs according to the agreements and review all aggregate cells. Neither full mode nor its data preflight has been run here.

## What is measured

Use seeds 42, 1337 and 2024 with source-only patient splits 80/10/10. Hold the trained model and source transformations fixed during evaluation on the source test set and all eligible target rows. Both domains can have multiple stays per person. Do not treat three predictions on the same population as independent replications. All results are retrospective software checks.

| Task | Unit | Metrics |
|---|---|---|
| Mortality | stay | AUROC, AP, ECE, Brier |
| Kidney function | stay, mg/dL | MAE, RMSE |
| Remaining length of stay | valid hour, hours | MAE, RMSE |
| Acute kidney injury | valid hour | AUROC, AP, ECE, Brier |
| Sepsis | valid hour | AUROC, AP, ECE, Brier |

AP uses average precision. ECE uses 20 equal-width bins. Classification without both classes has undefined AUROC. AP is undefined without positives. Paired changes use source minus target for AUROC and AP, target minus source for errors. Larger positive values indicate worse target scores. Full three-seed means and population standard deviations use only metrics with all three matched seeds. A missing value stays null in the local audit. The paired_seeds field preserves available support even for omitted summaries. Dispersion over seeds does not quantify patient sampling uncertainty.

Task modules perform training. An adapter then uses PyHealth ModelBenchmark to aggregate and serialize the paired evaluations and read the files back. It changes the evaluation hook and does not represent the default training pipeline. Look under OUT/leaderboard/research/rq3 for the ten result.json files. OUT/audit.json is a separate local audit of the 60 partitions, kept outside the leaderboard. Use a new root for every run. The native version field identifies the upstream source commit only. Never reuse a previous output tree for another runner revision, cohort or data release. Record SHA256SUMS with the private run manifest.

## Scientific limitations

The demo is small, many observations are correlated and some holdouts contain no positives. Outcome-based hospital selection in eICU, timing conventions, retrospective post-onset hours and different clinical proxies across databases preclude interpreting score changes as pure distribution shift. The eICU sepsis count in the earlier demo run is 868 stays. The reference text implies 867. A table-source check recovered the extra stay when nurse-charted respiration was included alongside vitalPeriodic. The independent historical membership has not been verified. Consult the separate task notes before using any score. This copy does not establish clinical generalization or complete the upstream paper protocol.
