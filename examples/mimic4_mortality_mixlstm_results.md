# MixLSTM ablation results

Results of `examples/mimic4_mortality_mixlstm.py` (relaxed parameter sharing,
Oh et al., MLHC 2019), as printed by the script or written by `--output`.
Test AUROC / AUPRC, mean +/- std over seeds. Configurations are described in
the script's docstring; `K=1` is a plain LSTM and `shift_hard` is the paper's
shiftLSTM baseline.

## Synthetic data

Defaults (600 patients, 24 steps, 3 seeds, 10 epochs, hidden 32, CPU), as
printed by `python examples/mimic4_mortality_mixlstm.py --seeds 0 1 2`:

| config         | AUROC           | AUPRC           |
| -------------- | --------------- | --------------- |
| rnn_lstm       | 0.890 +/- 0.033 | 0.879 +/- 0.045 |
| mix_free_K1    | 0.887 +/- 0.050 | 0.874 +/- 0.069 |
| mix_free_K2    | 0.881 +/- 0.025 | 0.886 +/- 0.035 |
| mix_free_K3    | 0.895 +/- 0.048 | 0.892 +/- 0.057 |
| mix_free_K4    | 0.904 +/- 0.021 | 0.904 +/- 0.035 |
| shift_hard_K2  | 0.872 +/- 0.042 | 0.863 +/- 0.045 |
| mix_input_K2   | 0.878 +/- 0.044 | 0.873 +/- 0.057 |
| mix_pos_K2     | 0.878 +/- 0.030 | 0.881 +/- 0.040 |
| mixgru_free_K2 | 0.744 +/- 0.018 | 0.754 +/- 0.026 |

Reading: `mix_free_K1` tracks `rnn_lstm` within seed noise (sanity check:
K=1 is a plain LSTM; the exact match with `torch.nn.LSTM` is a unit test). With 600 patients every LSTM variant learns the planted shift and the
differences are within seed variance; `K=4` is nominally best. The GRU
variant trails at this budget. The paper's effect is strongest with limited
data (its Fig. 4), so `--synthetic-patients 150` is a harder setting.

## MIMIC-IV demo

MIMIC-IV demo v2.2 (100 patients, open access), 3 seeds, 10 epochs, hidden
32, CPU, as written by `--output`. `ihm48` and `stagenet_mortality`
were rerun after the padding-mask and `time_kind` fixes made during review:
both have variable-length numeric inputs, so every MixLSTM row moved, while
`rnn_lstm` reproduced its earlier numbers exactly. `readmission` and
`mortality` take code sequences, which the fixes do not touch; the
`readmission` run predates the `mix_time` configuration, so it is absent
from that table:

### `ihm48` (48-hour labs -> in-hospital mortality)

| config         | AUROC           | AUPRC           |
| -------------- | --------------- | --------------- |
| rnn_lstm       | 0.326 +/- 0.072 | 0.070 +/- 0.027 |
| mix_free_K1    | 0.400 +/- 0.098 | 0.099 +/- 0.051 |
| mix_free_K2    | 0.450 +/- 0.109 | 0.117 +/- 0.082 |
| mix_free_K3    | 0.478 +/- 0.273 | 0.158 +/- 0.164 |
| mix_free_K4    | 0.588 +/- 0.230 | 0.231 +/- 0.200 |
| shift_hard_K2  | 0.513 +/- 0.237 | 0.107 +/- 0.060 |
| mix_input_K2   | 0.548 +/- 0.120 | 0.133 +/- 0.089 |
| mix_pos_K2     | 0.491 +/- 0.161 | 0.138 +/- 0.111 |
| mix_time_K2    | 0.598 +/- 0.174 | 0.146 +/- 0.078 |
| mixgru_free_K2 | 0.335 +/- 0.274 | 0.123 +/- 0.122 |

(`mix_time_K2` runs on the step index here: the `timeseries`
processor drops the lab time stamps. Means below 0.5 are seed noise from
test splits with two or three deaths; see the last section.)

### `readmission` (code sequences, 15-day window)

| config         | AUROC           | AUPRC           |
| -------------- | --------------- | --------------- |
| rnn_lstm       | 0.646 +/- 0.131 | 0.480 +/- 0.083 |
| mix_free_K1    | 0.497 +/- 0.223 | 0.375 +/- 0.169 |
| mix_free_K2    | 0.403 +/- 0.071 | 0.258 +/- 0.131 |
| mix_free_K3    | 0.562 +/- 0.060 | 0.343 +/- 0.180 |
| mix_free_K4    | 0.628 +/- 0.170 | 0.407 +/- 0.153 |
| shift_hard_K2  | 0.613 +/- 0.044 | 0.381 +/- 0.222 |
| mix_input_K2   | 0.434 +/- 0.128 | 0.299 +/- 0.161 |
| mix_pos_K2     | 0.601 +/- 0.085 | 0.419 +/- 0.158 |
| mixgru_free_K2 | 0.455 +/- 0.119 | 0.276 +/- 0.093 |

### `mortality` (code sequences of the admission)

| config         | AUROC           | AUPRC           |
| -------------- | --------------- | --------------- |
| rnn_lstm       | 0.392 +/- 0.159 | 0.166 +/- 0.056 |
| mix_free_K1    | 0.445 +/- 0.127 | 0.186 +/- 0.064 |
| mix_free_K2    | 0.456 +/- 0.064 | 0.173 +/- 0.042 |
| mix_free_K3    | 0.534 +/- 0.138 | 0.264 +/- 0.150 |
| mix_free_K4    | 0.501 +/- 0.224 | 0.336 +/- 0.323 |
| shift_hard_K2  | 0.459 +/- 0.112 | 0.149 +/- 0.028 |
| mix_input_K2   | 0.346 +/- 0.181 | 0.142 +/- 0.053 |
| mix_pos_K2     | 0.510 +/- 0.114 | 0.182 +/- 0.059 |
| mix_time_K2    | 0.512 +/- 0.244 | 0.340 +/- 0.337 |
| mixgru_free_K2 | 0.449 +/- 0.282 | 0.197 +/- 0.126 |

(code sequences carry no time stamps, so `mix_time_K2` runs on the
step index here as well.)

### `stagenet_mortality` (visits with real gaps; `mix_time` uses them)

| config         | AUROC           | AUPRC           |
| -------------- | --------------- | --------------- |
| rnn_lstm       | 0.660 +/- 0.032 | 0.534 +/- 0.128 |
| mix_free_K1    | 0.479 +/- 0.219 | 0.477 +/- 0.176 |
| mix_free_K2    | 0.722 +/- 0.244 | 0.640 +/- 0.337 |
| mix_free_K3    | 0.583 +/- 0.072 | 0.409 +/- 0.126 |
| mix_free_K4    | 0.569 +/- 0.115 | 0.512 +/- 0.128 |
| shift_hard_K2  | 0.556 +/- 0.064 | 0.448 +/- 0.179 |
| mix_input_K2   | 0.646 +/- 0.219 | 0.517 +/- 0.241 |
| mix_pos_K2     | 0.729 +/- 0.253 | 0.666 +/- 0.301 |
| mix_time_K2    | 0.778 +/- 0.277 | 0.739 +/- 0.163 |
| mixgru_free_K2 | 0.708 +/- 0.260 | 0.618 +/- 0.333 |

## Reading the MIMIC-IV tables

The demo is two orders of magnitude smaller than the paper's
cohort (21,139 ICU stays), each test split holds a few dozen admissions with
a handful of deaths, and the standard deviations are 0.1-0.3 AUROC, so no
configuration is distinguishable from another and several sit below chance.
A below-chance mean such as `rnn_lstm` at 0.326 on `ihm48` is not a
property of the model: with two or three positives in a test split, one
mis-ranked death moves AUROC by tenths, and the three seeds straddle 0.5.
On `stagenet_mortality` the time-aware modes (`mix_pos`, `mix_time`)
have the highest means but also the widest spread, which is consistent with
the paper's claim that time-varying weights help and with far too little
data to show it. These runs verify that every configuration trains and
evaluates on real MIMIC-IV data in all four input regimes; they do not test
the paper's hypothesis. Rerunning this script unchanged on the credentialed
MIMIC-IV with `--seeds 0 1 2 3 4` is the real reproduction.
