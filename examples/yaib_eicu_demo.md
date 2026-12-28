# eICU mortality subgroup demonstration

**Standalone demonstration only.** The primary aggregate uses the example's
`Population` reader. Equivalence to `eICUDataset` has not been established for
the cohort, features or labels. Do not compare these scores with runs using
`eICUDataset`, even if the stay counts agree.

## Reproduce the archived version

Use the repository root at commit `8739bfee9bb37c3522ad6fe1ce5dd1ec190c5b83`
with original file bytes. Both drivers are present. The literal `5aa22261`
in the version prefixes records the historical core revision.

The expected SHA-256 of PhysioNet's unmodified
`SHA256SUMS.txt` from the [Demo 2.0.1 files](https://physionet.org/content/eicu-crd-demo/2.0.1/)
is `eadde92e7e73248ce1c70e99fa8499c61c7239d6e7b32d1b4cf4746814870e21`.
Both drivers verify this manifest and the seven gzip files against its entries.

The following check needs only the checkout. The first six lines are the
holdout inputs in order. The supplementary driver uses lines 7 and 3, in
that order. Each suffix hashes the manifest digest followed by the source
digests as lowercase hexadecimal text without separators or newlines.

```sh
python - <<'PYCODE'
from hashlib import sha256
from pathlib import Path
import json

source = "eadde92e7e73248ce1c70e99fa8499c61c7239d6e7b32d1b4cf4746814870e21"
files = """922183fec3f06893d27193c1026df46fcc2ddf8759adc8fea3685f0bb0f07836  pyhealth/tasks/yaib_eicu.py
ec17398496153815fc23ee85a98ef072699947a731605b11170af42d37e0c762  pyhealth/benchmarks/subgroup_events.py
bdbaffb94b6c5cc16b768ce5f0a8a6554c3130cdf62a052e465dfc7ab363cfdf  examples/yaib_eicu_demo.py
ebd90598d20ad167523e8aad21d87e866b1832bf7b99f7cc32a794b3d433a7b4  pyhealth/benchmarks/subgroup_keyed.py
c080e17f8561f41ff7c91c33db1162c5eb9f6a41b5263b15e5937b17c7637f16  pyhealth/benchmarks/subgroup_result.py
1b2f8b1a401716711d923036f9affc409671784644a96a18eb2b8ac723d140f6  pyhealth/benchmarks/subgroups.py
03d5fd5f2f90b7d275b559bfbd5237de9405cf00e997fdbf0eb21bbbc9255f73  examples/oof_eicu_demo.py""".splitlines()
digests = []
for line in files:
    expected, name = line.split()
    actual = sha256(Path(name).read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit("Unexpected file bytes in " + name)
    digests.append(actual)

def suffix(parts):
    return sha256((source + "".join(parts)).encode("ascii")).hexdigest()

holdout = "demo-2.0.1-5aa22261-" + suffix(digests[:6])
oof = "supplementary-5fold-demo-5aa22261-" + suffix([digests[6], digests[2]])
result = Path("leaderboard/research/rq4/eicu-crd-demo-2.0.1/YAIBMortalityEICU/measurement-density-logit/result.json")
if holdout != json.loads(result.read_text())["version"]:
    raise SystemExit("Archived version mismatch")
print(holdout, oof, sep="\n")
PYCODE
```

This verifies the archived identifier only. It does not check data, scores,
the environment or unlisted dependencies. Preserve the original result and
version when reviewing later changes.

## Run with authorized data

Use [eICU Collaborative Research Database Demo v2.0.1](https://physionet.org/content/eicu-crd-demo/2.0.1/) from PhysioNet under the linked data license. Data credit goes to Johnson, Pollard, Badawi and Raffa, PhysioNet (2021), [doi 10.13026/4mxk-na84](https://doi.org/10.13026/4mxk-na84). No source data are distributed.

Set `DATA` to the directory containing the seven original gzip files,
`MANIFEST` to the file above and `OUT` to a fresh private directory.
Use CPU PyHealth with its test dependencies and Python assertions enabled.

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
