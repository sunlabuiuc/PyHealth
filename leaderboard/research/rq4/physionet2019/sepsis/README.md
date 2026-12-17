# RQ4 Public Aggregate Result — PhysioNet 2019 Early Sepsis Prediction

This directory holds the public, verifiable aggregate `result.json` produced for
**BTY-96** (*RQ4 Main step 1 of 3: uncertainty and calibration in
`ModelBenchmark` `result.json`*) on the open-access PhysioNet/CinC Challenge
2019 sepsis dataset.

## Provenance

- **Bounty**: `[BTY-96]` (RQ4 — Can we trust benchmark rankings?)
- **Code commit SHA**: `e4d1f7a2b6d3db1cdec73e88fc6d8b244460af0e`
- **Task config**: `leaderboard/research/rq4/physionet2019/sepsis/task.yaml`
- **Result schema**: `schema_version = 3` (`config_hash = 756e3542451120928efcd83d1bb14556853977bd549990997125b82bf8d59b57`)
- **Dataset**: PhysioNet/CinC Challenge 2019 Sepsis v1.0.0 (public; no DUA
  required)
  - Raw ICU stays: `40,336` (`training_setA`: `20,336`; `training_setB`: `20,000`)
  - Eligible stays under `PhysioNet2019Sepsis(clean_clinical_units=True, missing_mode="vital_ffill")` (default `max_stay_hours=60`): `38,739` (`1,597` excluded: onset at hour 0, zero observed pre-cutoff dynamic measurements, or pre-onset stay > 60 h)
  - Splits (`PatientSplit`, ratios `[0.8, 0.1, 0.1]`, seeds `[42, 1337, 2024]`):
    `30,991` train / `3,874` val / `3,874` test ICU stays per seed (`n_clusters = 3874`)
- **Runtime environment**: Linux, `Python 3.13.18`, `torch 2.14.1+cu130`,
  `polars 2.2.0`, `scikit-learn 1.7.2`, `litdata 0.2.76`, NVIDIA Tesla T4 GPU
  (wall time: `615.4 s` for all 3 seeds + 1,000 patient-clustered bootstrap draws
  per seed).

## Reproduction

1. Download the public PhysioNet 2019 training files (`training_setA/` and
   `training_setB/`) into `<INPUT_DIR>/physionet.org/files/challenge-2019/1.0.0/`
   (or set `task.dataset.download: true` in a local copy of `task.yaml`).
2. Create an `env.yaml` pointing `paths.input_dir` to `<INPUT_DIR>` (see
   `leaderboard/model/env.yaml`).
3. Run the following command from the PR HEAD (which includes `task.yaml`); the
   benchmark implementation corresponds to commit
   `e4d1f7a2b6d3db1cdec73e88fc6d8b244460af0e`:

```bash
python examples/benchmark_uncertainty_calibration.py \
  --task-yaml leaderboard/research/rq4/physionet2019/sepsis/task.yaml \
  --env path/to/env.yaml
```

## Summary of Aggregate Results (`SequenceTransformerNetwork`, 3 seeds)

| Metric | Mean ± Std (3 seeds) | Seed 42 (95% Patient-Clustered CI) | Seed 1337 (95% Patient-Clustered CI) | Seed 2024 (95% Patient-Clustered CI) |
| --- | --- | --- | --- | --- |
| `roc_auc` | `0.8165 ± 0.0178` | `0.7920` (`[0.7484, 0.8387]`) | `0.8336` (`[0.7926, 0.8726]`) | `0.8238` (`[0.7777, 0.8690]`) |
| `pr_auc` | `0.4806 ± 0.0339` | `0.5195` (`[0.4476, 0.5946]`) | `0.4855` (`[0.4080, 0.5641]`) | `0.4369` (`[0.3602, 0.5214]`) |
| `accuracy` | `0.9705 ± 0.0023` | `0.9677` (`[0.9623, 0.9732]`) | `0.9703` (`[0.9649, 0.9755]`) | `0.9734` (`[0.9682, 0.9783]`) |
| `f1` | `0.4340 ± 0.0258` | `0.4493` (`[0.3655, 0.5306]`) | `0.4550` (`[0.3684, 0.5388]`) | `0.3977` (`[0.3060, 0.4894]`) |
| `brier` | `0.0266 ± 0.0022` | `0.0293` (`[0.0244, 0.0343]`) | `0.0266` (`[0.0224, 0.0312]`) | `0.0239` (`[0.0199, 0.0282]`) |
| `ECE` | `0.0083 ± 0.0042` | `0.0143` (`[0.0095, 0.0198]`) | `0.0057` (`[0.0047, 0.0125]`) | `0.0050` (`[0.0051, 0.0115]`) |
| `loss` | `0.1170 ± 0.0118` | `0.1315` | `0.1170` | `0.1026` |

*Note on ECE*: In seed 2024, the percentile bootstrap lower bound (`0.005089`)
is slightly above the point estimate (`0.005028`) because expected calibration
error is a non-negative L1 bin-deviation statistic with small upward
finite-sample resampling bias near zero.

## Privacy & Artifacts Policy

Only the strict-JSON validated aggregate `sequence_transformer/result.json` is
committed here. No raw clinical records, `split.json`, `processors.pkl`, model
checkpoints, patient IDs, or per-sample predictions are included.
