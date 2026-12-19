# RQ4 public aggregate result: PhysioNet 2019 sepsis (BTY-96)

Aggregate `sequence_transformer/result.json` of `ModelBenchmark` with
patient-clustered bootstrap CIs, ECE and Brier (schema v3).

- **Implementation commit**: `e4d1f7a2b6d3db1cdec73e88fc6d8b244460af0e`
  (`task.yaml` is added by the PR HEAD).
- **Data**: PhysioNet/CinC 2019 v1.0.0 (public): 40,336 raw stays, 38,739
  eligible (`max_stay_hours=60`), split per seed 30,991 / 3,874 / 3,874
  (train / val / test, `PatientSplit`, seeds 42, 1337, 2024).
- **Run**: 1,000 bootstrap draws per seed, `resampling_unit="patient"`
  (3,874 clusters), Tesla T4, Python 3.13, torch 2.14.1, polars 2.2.0,
  scikit-learn 1.7.2, 615 s.

## Reproduce

Put `training_setA/` and `training_setB/` under
`<input_dir>/physionet.org/files/challenge-2019/1.0.0/`, then from the PR HEAD:

```bash
python examples/benchmark_uncertainty_calibration.py \
  --task-yaml leaderboard/research/rq4/physionet2019/sepsis/task.yaml \
  --env path/to/env.yaml
```

Only the aggregate `result.json` is committed: no patient IDs, splits,
checkpoints or per-sample predictions.
