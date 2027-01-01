# LaBraM-Base on TUAB and TUEV

The archived TUH results came from independent preparation, training and scoring
scripts against local PyHealth revision 096cc89c. Revision 78087121 contains
the same port files. Neither revision includes this adapter. New runs report
their own checkout revision and must not overwrite archived results. The CLI
rejects tracked and untracked changes before preparation. Applying a patch alone
does not create a clean, attributable revision. Historical publication and its
commit ancestry require the owner's separate approval.

## Inputs and environment

Use a clean checkout with Python 3.12 or 3.13 and the project dependencies.
From the repository root, install with `python -m pip install -e . PyYAML pytest`.
The reference environment used Python 3.13, torch 2.16.0, NumPy 2.5.5,
scikit-learn 1.10.0, MNE 1.13.2 and PyYAML 6.0.5. Use a compatible CUDA build
for the formal single-device configuration. CPU is available for diagnostics.
Obtain access to the [TUH corpus](https://isip.piconepress.com/projects/nedc/html/tuh_eeg/)
and the authors' [Base checkpoint](https://github.com/935963004/LaBraM/tree/main/checkpoints)
separately. The runner does not download either.

Set TUAB_ROOT to the v3.0.1 edf directory containing train and eval, each with
normal and abnormal subdirectories containing 01_tcp_ar. Set TUEV_ROOT to
the v2.0.1 edf directory containing train and eval with one directory per
subject and paired EDF and REC files. Set LABRAM_BASE to the local
labram-base.pth file and PRIVATE_OUTPUT to a fresh private output directory.
Keep outputs outside the source and data trees. The historical TUAB allocation
was 112 GiB of host memory; seed 0 MaxRSS was 111.97 GiB including file cache,
leaving effectively no headroom. Provision additional headroom for a new run.
Allow 32 GiB for TUEV, a single 40 GiB device and space for
70.1 and 9.62 GiB signal arrays plus checkpoints, histories and predictions.

## Commands

Run each command from the repository root with these environment settings.
Each invocation prepares the data once, fits both models on seeds 0–4 and
scores the official evaluation set. Use a fresh output location for retries.
There is no job submission, time slicing or checkpoint resume in this adapter.
Historical five-seed paired jobs on A100 MIG totaled about 64.3 hours for TUAB
and 7.3 hours for TUEV. These are historical totals, not measured runtimes for
this serial adapter. A shorter time limit may prevent completion. Preparation
or evaluation failure stops the invocation before the next model starts.

```bash
umask 077
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUBLAS_WORKSPACE_CONFIG=:4096:8
python leaderboard/research/rq5/signal/run_tuh.py tuab --data-root "$TUAB_ROOT" --checkpoint "$LABRAM_BASE" --output-dir "$PRIVATE_OUTPUT" --device cuda
python leaderboard/research/rq5/signal/run_tuh.py tuev --data-root "$TUEV_ROOT" --checkpoint "$LABRAM_BASE" --output-dir "$PRIVATE_OUTPUT" --device cuda
```

ModelBenchmark dispatches GRU and LaBraM as separate evaluations. The adapter
shares a single signal array and PatientSplit indices. It reads EDF files
through the referential task methods, avoiding dataset writes under the raw root.
TUAB stays in host memory. TUEV uses device memory. The GRU uses training-only
sample standard deviations. The earliest maximum validation AUROC (TUAB) or
Cohen's kappa (TUEV) selects each checkpoint. Only seed 0 validation selects
the GRU learning rate, with ties resolved toward the smaller rate.
Base drops incomplete updates of 512. The GRU keeps its final partial batch.

Only the following aggregate files are candidates for publication after review.

- `tuab/abnormality_detection/labram_base/result.json`
- `tuev/event_classification/labram_base/result.json`

Keep stdout and stderr private as well. EDF errors and tracebacks may include
paths containing patient identifiers. Do not publish raw logs.
Keep the entire private/ tree local, including intermediate ModelBenchmark
results, exclusion lists, patient and window identifiers, signals, predictions,
validation history, weights and bootstrap samples. Scoring uses paired patient
draws across models and seeds with replacement, seed 0, 1,000 draws. The
intervals condition on fitted models and treat paper values as fixed.

## Lightweight checks

```bash
CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q tests/core/test_rq5_tuh.py tests/core/test_rq5_signal_specs.py
```

Synthetic entry tests substitute EDF decoding and fitting. Separate tests run
both real fit branches with tiny substitute models, synthetic signals and
temporary files. They verify parameter updates, GRU early stopping, selection
of the earliest epoch when validation scores tie, best.pt reload and test.npz
outputs. Accumulation checks cover optimizer step counts and dropped tails only. Real model forwards are checked separately without gradient updates;
pretrained loading remains substituted. These checks do not validate full-data
parity, GPU throughput, external checkpoint compatibility or the independent
benchmark config parser. No scientific training or real EEG is used.
