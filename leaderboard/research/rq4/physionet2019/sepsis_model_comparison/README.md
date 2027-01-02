# RQ4 model comparison: PhysioNet 2019 sepsis (BTY-98)

Aggregate `result.json` of six models and two trivial baselines, and
`paired_gaps.json` with the paired bootstrap interval of every gap between two
models, per seed.

| Model | AUROC | AUPRC | ECE | Brier | AUROC, 50% of hours hidden |
|---|---|---|---|---|---|
| tcn | 0.881 | 0.505 | 0.0067 | 0.0259 | 0.860 |
| rnn | 0.874 | 0.490 | 0.0105 | 0.0267 | 0.848 |
| mlp | 0.841 | 0.459 | 0.0110 | 0.0275 | 0.833 |
| transformer | 0.827 | 0.447 | 0.0060 | 0.0274 | 0.821 |
| sequence_transformer | 0.824 | 0.481 | 0.0109 | 0.0263 | 0.796 |
| logistic_regression | 0.792 | 0.373 | 0.0087 | 0.0296 | 0.787 |
| sequence_length | 0.723 | 0.366 | 0.3269 | 0.1484 | 0.723 |
| time_since_admission | 0.722 | 0.366 | 0.3276 | 0.1484 | 0.722 |

Mean of three seeds. The two baselines are left out of the rankings.

The files leave out each seed's `missing_history` block, which repeats the scores in
the seed's `metrics`.

- **Implementation commit**: `27f418f74960e87386d4f9a2ecdc748fbe74b6f1`, plus
  `pyhealth/benchmarks/trivial_baselines.py` from #1896 (`c566c908`) for the
  baselines.
- **Data**: PhysioNet/CinC 2019 v1.0.0 (public), split and training settings as in
  BTY-96 (#1883): 38,739 eligible stays, 3,874 in the test set of each seed (42,
  1337, 2024).
- **Run**: 1,000 bootstrap draws per seed, resampled by patient; CPU, Python 3.12,
  torch 2.16.0, polars 2.2.0, scikit-learn 1.10.0, 72 minutes.

## Reading the numbers

- `sequence_transformer` has a mean AUROC of 0.824 here and 0.816 in #1883. Single
  seeds differ by up to 0.04 between the two runs, in both directions; #1883 ran on
  a GPU with other library versions.
- `sequence_transformer` handles missing values itself. The other five models get
  inputs standardized on the training split, with missing values at the training
  mean.
- Vital signs are forward-filled before hours are hidden, so a hidden value can
  survive in later hours, and the last column may look better than it should. The
  tau-b of 1.00 between that column and the AUROC ranking has the same limit.
- All ECE values of the six models are small (about 0.015 at most in any seed, and
  0.024 with hours hidden), so their ECE ranking rests on small differences.
- An AUROC gap between two models counts as significant when its paired 95% interval
  excludes 0 on the same side in all three seeds. There is no correction for the number of pairs.
- The report ranks the means of three seeds. Within a single seed, tau-b with the
  AUROC ranking is 0.73 to 0.87 for the last column and 0.20 to 0.33 for ECE.

## Reproduce

`PhysioNet2019Dataset(download=True)` currently fetches no files (#1938), so get the
data from the public bucket:

```bash
aws s3 sync --no-sign-request \
  s3://physionet-open/challenge-2019/1.0.0/training/ physionet2019/

python examples/rq4_physionet2019.py --root physionet2019 --results rq4_results \
  --work rq4_work --commit $(git rev-parse HEAD) --baselines

python examples/rq4_report.py --results rq4_results \
  --baselines sequence_length time_since_admission --output rq4_report
```

To build the report from the committed files, pass `--results leaderboard/research/rq4`.
Leave out `--baselines` in the runner if #1896 is not installed. Only
aggregates are committed: no patient IDs, splits, checkpoints or predictions.
