# TPC on MIMIC-IV In-Hospital Mortality: Ablation Results

This document records the hyperparameter ablation and baseline comparison for the
Temporal Pointwise Convolutional (TPC) model (`pyhealth/models/tpc.py`), run with
`examples/mimic4_mortality_tpc.py`.

Reference: Rocheteau, Liò, Hyland. *Temporal Pointwise Convolutional Networks for
Length of Stay Prediction in the Intensive Care Unit.* CHIL 2021.
https://arxiv.org/abs/2007.09483

## 1. Experimental setup

| Item | Setting |
|---|---|
| Dataset | MIMIC-IV v2.2 via `MIMIC4EHRDataset(tables=["labevents"])` |
| Task | `InHospitalMortalityMIMIC4` (one sample per admission: adults, stay over 48 h, labs from the first 48 h) |
| Patients / samples | 299,712 patients, 224,791 admissions, 6,244 deaths (2.8% mortality) |
| Features | The task's 27 lab itemids on PyHealth's default 1-hour grid, forward-fill imputation (0 = not yet measured) |
| Split | `split_by_patient`, 70 / 10 / 20 (train / validation / test); about 1,222-1,279 test deaths per split |
| Training | 15 epochs, PyHealth `Trainer`, batch size 32; test scores use the checkpoint with the best validation AUROC (`monitor="roc_auc"`) |
| Seeds | 3 per configuration; each configuration compared against default TPC paired by seed |
| Metrics | Test AUROC (primary), test AUPRC |
| Hardware | Local laptop, NVIDIA RTX 5090, CUDA 12.8 PyTorch build, 4 background processes in parallel |
| Preprocessing | Per-feature divide-by-training-mean scaling applied to all models (TPC is invariant to it; without it the TCN and Transformer baselines score at chance level) |

Each sweep configuration changes **one** hyperparameter and keeps all others at the
default.

## 2. Hyperparameters varied

| Hyperparameter | Values tested |
|---|---|
| Dropout | 0.0, 0.5 |
| Temporal channels (`temp_channels`) | 4, 16 |
| Pointwise size (`point_size`) | 8, 32 |
| Learning rate | 1e-4, 1e-2 |

8 configurations x 3 seeds = 24 runs, plus the default TPC runs (3 seeds).

## 3. Results

### 3.1 Hyperparameter sweep (full data, 15 epochs, mean of 3 seeds)

| Configuration | Mean test AUROC | Change vs default TPC |
|---|---|---|
| Default TPC | 0.811 | n/a |
| dropout 0.0 | 0.816 | +0.005 |
| dropout 0.5 | 0.798 | -0.013 (worse in all seeds) |
| temp_channels 4 | 0.810 | -0.001 |
| temp_channels 16 | 0.812 | +0.001 |
| point_size 8 | 0.808 | -0.003 |
| point_size 32 | 0.812 | +0.001 |
| lr 1e-4 | 0.806 | -0.005 |
| lr 1e-2 | 0.783 | -0.028 (worse in all seeds) |

Paired seed standard deviation of the differences: 0.001-0.004.

### 3.2 Model comparison (full data, 15 epochs, mean of 3 seeds)

| Model | Test AUROC | Test AUPRC |
|---|---|---|
| TPC | 0.811 | 0.168 |
| LSTM | 0.787 | 0.160 |
| Transformer | 0.774 | 0.115 |
| TCN | 0.762 | 0.147 |

TPC beat every baseline in all 3 seeds on both AUROC and AUPRC (paired AUROC gaps
0.017-0.054).

## 4. Findings

1. **Learning rate has the largest effect.** lr 1e-2 was worst in every seed
   (-0.028 AUROC); lr 1e-4 was slightly worse than default (-0.005).
2. **Heavy dropout hurts.** Dropout 0.5 was worse than default in every seed
   (-0.013).
3. **Dropout 0.0 is the best configuration (+0.005)**, but the gain is small
   relative to the paired seed standard deviation, so it is best read as a tie with
   the default.
4. **Model capacity has no measurable effect.** `temp_channels` and `point_size`
   changed AUROC by 0.003 or less.
5. **TPC benefits from longer training; the baselines do not.** In earlier 5-epoch
   runs (not tabulated here), going from 5 to 15 epochs changed the baselines by at most 0.004 AUROC but raised TPC by 0.009 in
   every seed, with the same ranking, so the 5-epoch comparison did not
   disadvantage the baselines.
6. **TPC is parameter-efficient but slower.** TPC has 60,863 parameters versus
   135,809 (Transformer), 201,473 (LSTM) and 267,905 (TCN), but a 15-epoch TPC run
   took about 70 minutes versus about 42-44 minutes for the baselines while sharing
   the machine.

## 5. Considerations

- Only one hyperparameter was changed at a time, so interactions (for example
  dropout x learning rate) were not tested.
- 8 of the 24 full-data sweep runs show inflated wall-clock times (239 or 344
  minutes) because the laptop went to sleep; those timings are not valid. A clean
  default TPC run takes 74-79 minutes with four jobs running in parallel.
- Per-configuration AUPRC for the sweep is not reported here; the raw values are in
  the results CSVs written by the script.

## 6. Reproducing

Run the experiments with `examples/mimic4_mortality_tpc.py`, pointing it at the
MIMIC-IV v2.2 folder that contains `hosp/` and `icu/`. The script appends one row
per run (config, seed, test AUROC/AUPRC, parameter count, time) to the CSV given
by `--csv`. The CSVs are not included in the repository because MIMIC-IV results
are produced locally under its data use agreement.

```
python examples/mimic4_mortality_tpc.py --root /path/to/mimic-iv-2.2 \
    --configs tpc lstm transformer tcn --epochs 15 --csv full15.csv
python examples/mimic4_mortality_tpc.py --root /path/to/mimic-iv-2.2 \
    --configs dropout_0.0 dropout_0.5 temp_channels_4 temp_channels_16 \
    point_size_8 point_size_32 lr_1e-4 lr_1e-2 --epochs 15 --csv sweep15.csv
``` When launching several
processes in parallel, give each its own working directory so the PyHealth
`Trainer` checkpoint folders do not collide.
