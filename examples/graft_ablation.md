# GRAFT Monte Carlo imputation ablation

Contributor: Zisu Jiang (NetID: zisuj2).

Paper: Ashhad, Hoehndorf and Henao, *GRAFT: Decoupling Ranking and Calibration
for Survival Analysis*, https://arxiv.org/abs/2602.07884.
Reference code: https://github.com/anonymous-785-u/GRAFT (MIT; attribution and
license accompany `pyhealth/models/graft.py`).

## Run

Install PyHealth from this checkout and the optional example dependency
`lifelines`. No `torchsort` or GPU is required.

```bash
python examples/support2_survival_graft.py --synthetic --epochs 2 --seeds 42
python examples/support2_survival_graft.py --root /path/to/support2 \
  --epochs 150 --patience 15 --seeds 42 43 44 --output /outside/repo/graft.json
python -m pytest tests/core/test_graft.py -q
```

The real-data directory must contain `support2.csv` with `sno` patient IDs.
The public UCI CSV is available at
https://archive.ics.uci.edu/static/public/880/data.csv; rename `id` to `sno`.
The example does not download data. It reuses the existing
`survival_mdn_data.read_support2` helper, which loads the actual PyHealth
`Support2Dataset`, filters the 8,873-patient complete-case cohort, and encodes
27 covariates. Synthetic mode checks execution only and is not used as evidence
of clinical performance. Keep datasets, caches and raw run artifacts outside
the source repository; only this curated results document belongs in the PR.

## Protocol

The question is whether the paper's default Monte Carlo count M=5 gives a useful
accuracy/stability/cost tradeoff compared with M=1 and M=10. This varies M,
whereas the paper's neighborhood/gating experiments vary other components.

One fixed seed-42 event-stratified 60/20/20 split gives 5,323 training,
1,775 validation and 1,775 test patients. Standardization and the local KM
imputer use training rows only. Training seeds 42/43/44 are matched across arms;
separate RNG streams control batch order and imputation, with identical initial
weights and network noise per seed. The batch size is 64, hidden width 32,
Adam learning rate 0.001, weight decay 0.0001, dropout 0.2, gate sigma 0.5,
gate penalty 0.01 and rank smoothing 0.1. Neighborhoods exclude self, require
at least 30 neighbors and 10 events, and search at most 200 neighbors. We cap
training at 150 epochs, stopping after 15 epochs without improved validation
C-index and restoring the best checkpoint. The test set never chooses epochs.

A one-dimensional penalized CoxPH calibrator (penalty 0.01) fits training scores
and outcomes only. IPCW IBS uses a training-fitted censoring KM, event weights
at the left limit, and a shared 50-point grid between the 10th and 80th training
duration percentiles. Inference scores increase with survival time.

## Measured SUPPORT2 results

Mean +/- sample SD over three training seeds on the single fixed split:

| M | Test C-index (higher) | Test IPCW IBS (lower) | Training seconds | Seconds/epoch |
|---|---|---|---|---|
| 1 | 0.59129 +/- 0.00221 | 0.21948 +/- 0.00116 | 3.658 +/- 0.981 | 0.1687 +/- 0.0020 |
| 5 | 0.59204 +/- 0.00106 | 0.21884 +/- 0.00021 | 4.998 +/- 1.672 | 0.1772 +/- 0.0106 |
| 10 | 0.59205 +/- 0.00108 | 0.21880 +/- 0.00016 | 4.912 +/- 1.334 | 0.1762 +/- 0.0082 |

Per-seed values, allowing the paired comparisons to be checked:

| Seed | M | C-index | IBS | Epochs / best epoch |
|---|---|---|---|---|
| 42 | 1 | 0.588759 | 0.220800 | 17 / 2 |
| 42 | 5 | 0.590894 | 0.218985 | 36 / 21 |
| 42 | 10 | 0.590913 | 0.218836 | 36 / 21 |
| 43 | 1 | 0.592817 | 0.219018 | 20 / 5 |
| 43 | 5 | 0.592983 | 0.218942 | 20 / 5 |
| 43 | 10 | 0.593062 | 0.218930 | 20 / 5 |
| 44 | 1 | 0.592290 | 0.218613 | 28 / 13 |
| 44 | 5 | 0.592240 | 0.218607 | 28 / 13 |
| 44 | 10 | 0.592182 | 0.218622 | 28 / 13 |

M=5 minus M=1 has mean paired C-index change +0.000750; M=10 minus M=5
changes it by +0.000013. These are small exploratory effects. Three repeated
training seeds do not establish statistical significance or population
uncertainty. Test metric dispersion is smaller for M=5/10 in these runs, but
does not measure conditional gradient variance.

Timings include minibatch training and per-epoch validation on CPU, excluding
imports, data parsing, shared imputer construction (0.426 seconds), calibration
and test evaluation. Runs are sequential, without randomized order or a timing
warm-up, so short timing differences are noisy. Different early stopping epochs
confound total training time. The score's soft ranks are shared across M draws
by algebraically equivalent vectorization, so cost need not scale linearly in M.

Environment: Python 3.12.9, PyTorch 2.15.0+cpu, Windows, PyHealth base revision
7678f32. The installed PyTorch wheel is CPU-only; the local GPU was not used.

## Reproduction limits and failure analysis

The paper reports SUPPORT C-index 0.6143 and IBS 0.1891. Our results are lower
in C-index and higher in IBS, but this is not a like-for-like numeric replication:
the example uses PyHealth's 27-feature encoding rather than the paper's pycox
representation, a fixed split rather than three-fold CV, a different evaluation
grid, and validation-based checkpoint selection. We also fit preprocessing only
on training rows rather than before splitting, as the released script does.
Do not interpret the IBS difference as an isolated model-quality difference.

For 45.06% of censored **training** subjects, the fitted local KM has no positive
finite event mass after their censoring time. The reference's fallback convention
assigns 1.1 times the censoring time in that case. These targets are deterministic
for every M and limit the potential benefit of additional draws. This is an
estimator-support limitation, not evidence that a larger M repairs tail bias.

The sampler uses the KM step-function mass, avoiding interpolation between KM
jumps; the reference interpolates survival at the censoring time. Both truncate
unidentified tail mass to finite observed support and use the same fallback.
This methodological difference is explicit rather than claimed to be identical.

The portable soft-rank implementation computes the L2 permutahedron projection
with PAVA block discovery and differentiable tensor block means. It avoids a
compiled torchsort extension; known projections, ties and finite-difference
gradients are tested. GPU use would involve CPU synchronization in this path.

This contribution implements the ranking model and a reusable training-only
imputer; Cox calibration stays in the example. It does not add a dataset or
task and does not claim the full-pipeline extra credit. A future evaluation
should align encoding/splits/time grids, repeat across folds and investigate
tail handling before drawing stronger conclusions.
