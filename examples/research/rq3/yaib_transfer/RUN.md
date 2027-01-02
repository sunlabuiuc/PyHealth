# Reproduce the YAIB transfer demo with patient intervals

Run from the repository root in a clean checkout containing this example. Keep any inputs and generated outputs outside the repository.

## Identify the code

The public demo run used PyHealth reference `dfa5e53c6728bce0570c1979353c87c94869f61d`. Its local source snapshot had a different Git history. All 813 files under `pyhealth/` and all 13 PR changes were checked against the reference by Git blob ID. The launcher's built-in verification covers 13 modified files and three core benchmark files. The native result version identifies that source reference. Record the actual checkout, the two example manifests and dependency versions for each run.

The original R2 execution archive had SHA-256 `c59d4de6c78319e75f4a418ce1806210e36fcd27f5977ce2a2c93d8f42bbdc37`. The example renames four standalone test scripts to avoid accidental pytest collection and updates formatting, imports, dictionary syntax, validation errors for invalid input types, a reference check loop, documentation and manifest pins. The underlying training and scoring formulas are unchanged. The measured results come from the R2 archive. The source in this example received separate preflight and synthetic checks after cleanup.

## Prepare an offline environment

Use Bash 5 on Linux with GNU coreutils, `taskset`, Python 3.12 and the repository dependencies already installed. The supplied tree must expose PyHealth 2.2.0 with the transfer interfaces. The reference environment included PyTorch 2.11.0 on CPU, NumPy 2.4.4, Polars 2.2.0 and scikit-learn 1.8.0. Keep pandas and SciPy available too. Record the environment you actually use. Disable network access at the host or container level. Worker socket checks alone cannot provide that isolation.

Set the following shell variables to absolute local directories. Optionally set `TREE` to a separate clean checkout of the exact reference revision. The default is the checkout containing this example.

| Variable | Directory |
|---|---|
| `MIMIC` | [MIMIC-IV Demo 2.2](https://physionet.org/content/mimic-iv-demo/2.2/) root containing `hosp/`, `icu/` and `LICENSE.txt` |
| `EICU` | [eICU-CRD Demo 2.0.1](https://physionet.org/content/eicu-crd-demo/2.0.1/) root containing `patient.csv.gz` and `LICENSE.txt` |
| `RUN_PARENT` | Existing private writable directory outside the checkout, inputs and dependencies, on a filesystem supporting symlinks and POSIX directory rename |

Keep the original compressed tables. The launcher checks all 24 entries in `demo.json`, including both licenses. Each eICU filename must have a unique case-insensitive match.

## Run once

Use the same Bash session for both blocks. The reference invocation supplied two dependency directories through repeated `--site` options. For a single installed environment the block discovers its Python package directory before disabling site startup. For split dependencies set `SITE1` and `SITE2` to the two trusted import roots in priority order. Workers search the task directory and source tree first, followed by those roots and the interpreter's default package directory. The isolated process ignores `PYTHONPATH`.

```bash
set -euo pipefail
umask 077
ROOT=$(pwd -P)
TREE=${TREE:-$ROOT}
RUNNER="$ROOT/examples/research/rq3/yaib_transfer"
PY=$(type -P python3.12)
: "${MIMIC:?Set MIMIC}" "${EICU:?Set EICU}" "${RUN_PARENT:?Set RUN_PARENT}"

(
  cd "$RUNNER"
  sha256sum --check - <<'DIGESTS'
39b5e6c8d24aa7ad79b9d355e23b8c29b1d3f4dc38b16f38f7b07451f9ccf1e5  SHA256SUMS
e2b0da141886ec371df509894733f2ef94832f0317debbb21491e758d2b1a5cb  SYNTHETIC.sha256
DIGESTS
  sha256sum --check SHA256SUMS SYNTHETIC.sha256
)

SITE1=${SITE1:-$("$PY" -IB -c 'import sysconfig; print(sysconfig.get_path("purelib"))')}
sites=(--site "$SITE1")
if [[ -n "${SITE2:-}" ]]; then
  sites+=(--site "$SITE2")
fi
CPU=$("$PY" -IBS -c 'import os; print(min(os.sched_getaffinity(0)))')
WORK=$(mktemp -d "$RUN_PARENT/yaib.XXXXXXXX")
OUT="$WORK/demo"
(
  cd "$WORK"
  libs=()
  for key in LD_LIBRARY_PATH LIBRARY_PATH; do
    if [[ -v $key ]]; then
      libs+=("$key=${!key}")
    fi
  done
  env -i PATH="$PATH" "${libs[@]}" LANG=C.UTF-8 HOME="$WORK" TMPDIR="$WORK" \
    CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
    taskset -c "$CPU" "$PY" -IBS "$RUNNER/run.py" \
    --tree "$TREE" --mimic "$MIMIC" --eicu "$EICU" \
    "${sites[@]}" --mode demo --intervals --out "$OUT"
)
```

Leave `OUT` absent until the launcher publishes it. To check inputs only, append `--preflight` to the command. That option exits before fitting. The [synthetic test](synthetic/README.md) uses substitute workers.

The command above runs the actual task modules sequentially on one allowed CPU. The tasks fit on the source training split and evaluate frozen models on the source test split and eligible target cohort. A separate writer uses `ModelBenchmark` to save and read back the aggregate results. Omitting `--intervals` selects point estimates alone. The launcher assigns private worker paths and caches. Leave `RQ3_INTERVALS` unset.

## Select the ten aggregate files

Require a zero exit and all 16 expected JSON files under `$OUT`. These comprise ten native results, five interval reports and one audit. A preflight message or an empty directory is insufficient. On failure, keep the failed run private and use a fresh directory for any retry. This block copies only the five task/model pairs for each direction, preserving the directories that distinguish the ten identically named files.

```bash
REVIEW="$WORK/review"
(
  cd "$OUT"
  test -s audit.json
  mkdir -m 700 "$REVIEW"
  for direction in mimic4_to_eicu_demo eicu_to_mimic4_demo; do
    for pair in mortality/stay_logistic kidney/creatinine_regression \
                los/hourly_prefix aki/hourly_binary sepsis/hourly_logistic; do
      file="leaderboard/research/rq3/$direction/$pair/result.json"
      test -s "$file"
      test ! -L "$file"
      cp --parents -- "$file" "$REVIEW/"
    done
  done
)
```

## Before review

1. **Provenance and scope.** Confirm the code and input digests, dependency environment and `mode=demo`. Inspect the ten files in `REVIEW` for aggregate metrics and metadata only. Keep inputs, logs, caches, the audit and interval files private. Review the resulting aggregates before sharing.
2. **Paired support.** Check the 60 split rows and gaps in `$OUT/audit.json` against `metadata.paired_seeds`. Native means and population standard deviations require all three matched seeds (42, 1337, 2024). Preserve undefined values. Degradation is source minus target for AUROC and average precision, target minus source for errors.
3. **Intervals.** Match the five `$OUT/intervals/<task>.json` digests to `audit.json` and inspect all 32 direction-by-metric summaries. With fixed fits, 2,000 patient-cluster draws use seed 915. Intervals require complete original support and at least 1,900 valid draws. They describe evaluation-patient sampling uncertainty. The native standard deviations describe variation over seeds.
