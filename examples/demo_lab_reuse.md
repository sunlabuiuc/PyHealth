# Frozen reuse across admission and ICU lab windows

This is a CPU consistency check on the public
[MIMIC-IV Clinical Database Demo 2.2](https://physionet.org/content/mimic-iv-demo/2.2/).
The small encoders and probes fit **only synthetic sequences**. None of the
selected demo item embedding rows received a synthetic training update.
Shared reuse reduced encoder work but **increased CPU time** in all four
reference comparisons. Official weights, official code mappings and clinical
performance remain untested.

## Run from the repository root

Start at `7076310f70d12c41d09f1251e201aefa39c461a6` with the three additions
applied. Use the checkout's Python environment and dependencies from
`pyproject.toml`, plus pytest, Ruff and a MessagePack codec for the synthetic
mapping fixtures. The reference run used Python 3.12.13, PyHealth 2.2.0, torch
2.11.0 on CPU, transformers 4.53.2, NumPy 2.4.4, Polars 2.2.0, ormsgpack 1.12.2,
pytest 9.2.0 and Ruff 0.17.8. Keep Python assertions enabled.

Supply two exported variables. `DEMO` points to the local demo root with its
original `LICENSE.txt` and the following original compressed CSV tables.
`MANIFEST` points to the original unedited SHA-256 list for release 2.2, with
digest `19dfd55fac45035ba8e9f4c7e59180ee5184e877504f098e517a434d2646366a`.
Keep the data outside the checkout and follow the source license.

- `hosp/` contains `patients`, `admissions`, `d_labitems` and `labevents`.
- `icu/` contains `icustays`, `chartevents` and `outputevents`.
- Each table name ends in `.csv.gz`. No download or official artifact is needed.

Run this single shell block. Checks go to stderr and only the measured JSON
summary goes to stdout. The last command alone runs the example.

```sh
sh -eu <<'CHECK'
: "${DEMO:?set DEMO}" "${MANIFEST:?set MANIFEST}"
export CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export RAYON_NUM_THREADS=1 POLARS_MAX_THREADS=1 NUMEXPR_NUM_THREADS=1
export AWS_EC2_METADATA_DISABLED=true OUTDATED_IGNORE=1
set -- examples/demo_lab_reuse.py tests/core/test_demo_lab_reuse.py
git diff --cached --check >&2
ruff check --no-cache --extend-select E501,I "$@" >&2
ruff format --no-cache --check "$@" >&2
python -B -m pytest -p no:cacheprovider -v --tb=short --durations=3 "$2" >&2
python -B -m examples.demo_lab_reuse "$DEMO" "$MANIFEST"
CHECK
```

## What to verify

`demo_lab_coverage` retains the first cell per measurement time and item, then
filters to finite values. Measurement and storage must both fall in the closed
48 h admission window. `los_lab_window` uses native YAIB eligibility, item
rules and storage time, with ICU entry ≤ measurement ≤ storage < 24 h cutoff.
The example reconstructs each ordered series from its admission and resolves
a unique source stay. Task, patient, admission, optional ICU stay and cutoff
identify each window in memory. Cohorts can overlap and use retrospective
eligibility criteria. No prospective or outcome inference follows.

`trained_cache.fit` uses 256 artificial sequences, seed 195 and 64 steps per
model before the demo is opened. Each backbone changes exactly the 64 synthetic
item rows as well as other parameters. The replay uses only event time and
local item ID in the fixed 50000–59999 space. Values and units affect eligibility
only. No birth time is supplied. CLMBR collapses same-day repeat codes. Both
encoders retain at most 128 tokens.

Use 80/10/10 patient splits, seeds 42, 1337 and 2024, nested training fractions
1%, 5%, 10%, 25% and 100%, with fixed holdouts per seed. After cohort checks,
each path can load only the current training windows. A forward hook counts
actual encoder rows and calls. Compare each encoder separately over 15 panels
with a maximum batch size of 16. Each entry below shows rows / calls.

| View | People / windows / labs | Direct | Fresh per panel | Shared | Immediate replay |
| --- | --- | --- | --- | --- | --- |
| Admission | 98 / 214 / 5381 | 713 / 54 | 713 / 54 | 213 / 35 | 0 / 0 |
| ICU | 88 / 117 / 7377 | 416 / 33 | 416 / 33 | 117 / 24 | 0 / 0 |

Every path still reads 713 or 416 windows per encoder, including replay.
Shared state stays within one task, frozen model and preprocessing scope.
The example checks the read order, rejects out-of-split access and scope
changes, and checks vectors and probe probabilities against direct encoding
with `atol=1e-6` and `rtol=1e-5`. Probe classes must agree and immediate replay
must match shared output bit for bit. Timing covers the path through the probe
and excludes fitting and cohort construction. Integrity checks cost CPU time.
Use counts and tolerances for comparisons across machines. No row data,
weights, embeddings or split lists are exported.
