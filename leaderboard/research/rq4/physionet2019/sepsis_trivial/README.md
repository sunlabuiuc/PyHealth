# RQ4 Public Trivial-Baseline Results: PhysioNet 2019 Sepsis (BTY-97)

Aggregate `ModelBenchmark` `result.json` files for the RQ4 trivial-baseline
suite on open-access PhysioNet/CinC Challenge 2019 sepsis v1.0.0.

- **Implementation commit**: `e92c79fc40fc479df6bef115b9ff8429085239f8`
  (`task.yaml` is added by the PR HEAD).
- **Cohort & splits**: 40,336 raw stays, 38,739 eligible under
  `PhysioNet2019Sepsis(clean_clinical_units=True, missing_mode="vital_ffill")`
  (default `max_stay_hours=60`), `PatientSplit(ratios=[0.8, 0.1, 0.1],
  seeds=[42, 1337, 2024])` (30,991 train / 3,874 val / 3,874 test per seed).
- **Note**: `PhysioNet2019Sepsis` exposes `x`, `x_time`, and `seq_length`
  without a static demographics field, so `SequenceLengthBaseline`,
  `CountBaseline` (`count_mode="codes"`), and `TimeSinceAdmissionBaseline` are
  evaluated here (`DemographicsBaseline` applies to tasks with static/demographic
  fields such as YAIB MIMIC-IV / MIMIC-III / eICU).
- **Environment**: Linux, Python 3.13.18, torch 2.14.1+cu130, polars 2.2.0,
  scikit-learn 1.6.1, litdata 0.2.76, NVIDIA Tesla T4.

## Reproduce

Place `training_setA/` and `training_setB/` under
`<input_dir>/physionet.org/files/challenge-2019/1.0.0/`, configure `env.yaml`
with `paths.input_dir`, and run from the PR HEAD:

```bash
python examples/benchmark_trivial_baselines.py \
  --task-yaml leaderboard/research/rq4/physionet2019/sepsis_trivial/task.yaml \
  --env path/to/env.yaml
```

Only aggregate `result.json` files are committed: no patient IDs, splits,
checkpoints, or per-sample predictions.
