# RQ7 Clinical Translation Benchmark Configs

Leaderboard task configurations for RQ7 (*Do existing clinical benchmark tasks
translate to newer ones?*, `docs/research/rq7_clinical_tasks.rst`).

## Included Tasks

| Role | Task ID | Config File | PyHealth Task | Label Mode |
| --- | --- | --- | --- | --- |
| Existing | `yaib_mimic4_mortality` | `yaib_mimic4_mortality.yaml` | `YAIBMortalityMIMIC4` | `binary` |
| Existing | `yaib_mimic4_aki` | `yaib_mimic4_aki.yaml` | `YAIBAKIMIMIC4` | `timeseries_binary` |
| Existing | `yaib_mimic4_sepsis` | `yaib_mimic4_sepsis.yaml` | `YAIBSepsisMIMIC4` | `timeseries_binary` |
| Existing | `mortality` | `mimic4_mortality.yaml` | `InHospitalMortalityMIMIC4` | `binary` |
| Existing | `readmission` | `mimic4_readmission.yaml` | `ReadmissionPredictionMIMIC4` | `binary` |
| New | `dka` | `mimic4_dka.yaml` | `DKAPredictionMIMIC4` | `binary` |

Every task config evaluates all six RQ1 model families using the exact IDs
expected by `examples/clinical_tasks/rq7_report.yaml`:

- `logistic_regression` (`tabular` view)
- `gradient_boosting` (`tabular` view, `HistGradientBoostingModel`)
- `rnn_gru`, `rnn_lstm` (`jagged` view, `RNN_V2`)
- `transformer` (`sequence` view, `Transformer`)
- `stagenet` (`stagenet` view, `StageNet`)
- `ehr_foundation_model` (`events` view, `RQ7FoundationModel` / `CLMBR`)

All runs share `PatientSplit(ratios=[0.8, 0.1, 0.1], seeds=[42, 1337, 2024])`
and emit `result.json` files with patient-level bootstrap details
(`TranslationBenchmark`) under `<output_dir>/<task_id>/<model_id>/result.json`.

## Running

On credentialed MIMIC-IV (after updating `env.yaml` paths):

```bash
python examples/clinical_tasks/rq7_benchmark.py \
    --config-dir leaderboard/model/rq7 \
    --report-output rq7_report
```

End-to-end verification on synthetic cohorts (no credentialed data or GPU
required):

```bash
python examples/clinical_tasks/rq7_benchmark.py \
    --synthetic \
    --output rq7_synthetic_run
```

## Plugging in Incoming Clinical Tasks (`BTY-119`--`BTY-123`)

Placeholders for `cauti`, `cardiac_arrest`, `unplanned_intubation`,
`asthma_exacerbation`, `antibiotic_susceptibility`, and `rop` are registered
in `pyhealth.benchmarks.get_rq7_task_registry()`. Once a task merges, register
its task class with `register_rq7_task(..., overwrite=True)` and add a
corresponding `<task>.yaml` here (generated via `build_rq7_task_config`).
