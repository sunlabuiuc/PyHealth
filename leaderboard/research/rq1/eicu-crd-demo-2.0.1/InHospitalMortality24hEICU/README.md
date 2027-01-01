# RQ1 table and figure: eICU demo (BTY-79)

**A demo, not a finding.** It shows that the three arms run from raw data to the main
table and figure. Each test part has 12 to 17 deaths, and a paired test needs at
least 20, so every comparison says "not tested".

| Arm | Best model | AUROC (95% CI) | AUPRC (95% CI) | ECE |
|---|---|---|---|---|
| Foundation | `llm_ehr_encoder` | 0.609 (0.519 to 0.710) | 0.218 (0.150 to 0.338) | 0.037 |
| Specialized | `transformer` | 0.564 (0.480 to 0.650) | 0.128 (0.094 to 0.213) | 0.067 |
| Feature-engineered | `autoimprove` | 0.583 (0.502 to 0.671) | 0.142 (0.104 to 0.249) | 0.070 |

Means of three seeds. `rnn` has a higher test AUROC (0.627), but the best model is
chosen on validation.

- **Implementation commit**: `5704eef94dc1a4bfaf88c962683dccc4975d68c1`, "Add the RQ1
  main table and figure" (#2032).
- **Data**: eICU Collaborative Research Database Demo 2.0.1 (open access),
  `InHospitalMortality24hEICU`: 1,247 patients, split 0.8/0.1/0.1 by patient with seeds
  42, 1337 and 2024; 125 test patients per seed.
- **Models, label sizes and settings**: as in `examples/rq1_eicu_demo.py`. The encoder
  is Qwen3-Embedding-0.6B, revision `97b0c614`. The figure has 5 and 100% of the labels.
- **Run**: `llm_ehr_encoder` on an Apple GPU (`--device mps`), the rest on the CPU; Python
  3.12, torch 2.16.0, scikit-learn 1.10.0, polars 2.2.0, transformers 5.27.1; 1,000
  bootstrap draws over whole patients. AutoImprover's search ran before the last code
  changes; repeated for seed 42 shortly before this commit, it gave the same predictions.

## Reproduce

Put `patient`, `diagnosis`, `medication` and `physicalExam` (`.csv.gz`) from
https://physionet.org/content/eicu-crd-demo/2.0.1/ in one folder.

```bash
python examples/rq1_eicu_demo.py --root <data folder>
python examples/rq1_report.py --results output/rq1 --output output/report
```

To build the table and figure from the committed files, without the data:

```bash
python examples/rq1_report.py --results leaderboard/research/rq1 --output output/report
```

Only aggregates are committed: no patient ids, splits, checkpoints or predictions.
