# RQ1 task grid

One file per task for
[RQ1](https://pyhealth.readthedocs.io/en/latest/research/rq1_foundation_models.html):
do EHR foundation models beat specialized and feature-engineered models?

`python leaderboard/model/run.py` without arguments doesn't run these files. Name
the ones you want:

```bash
python leaderboard/model/run.py --dev leaderboard/model/rq1/mimic4_*.yaml   # up to 1000 patients
python leaderboard/model/run.py leaderboard/model/rq1/mimic4_*.yaml         # the full run
```

Set your folders in `leaderboard/model/env.yaml`, or in a copy passed with `--env`.
Each task's `root` is relative to `paths.input_dir`. To try the grid on an open demo,
put the demo (or a link to it) at that path. A full run also rewrites
`leaderboard/model/leaderboard.json`, so don't commit that change with RQ1 results.

Two of the roots aren't PhysioNet folders:

- `EHRSHOT_ASSETS` is the folder of that name from
  [EHRSHOT](https://som-shahlab.github.io/ehrshot-website/), which needs a signed
  agreement. The grid reads `data/ehrshot.csv`, `splits/person_id_map.csv` and
  `benchmark/<task>/labeled_patients.csv`, for example
  `benchmark/guo_icu/labeled_patients.csv`.
- `omop` is any OMOP CDM export as CSV files, all in this one folder: `person.csv`,
  `visit_occurrence.csv`, `death.csv`, `condition_occurrence.csv`,
  `procedure_occurrence.csv` and `drug_exposure.csv`.

## What runs today

| Tasks | Files | Specialized | Feature-engineered | Foundation |
|---|---|---|---|---|
| Mortality, readmission, length of stay | `mimic4_*`, `eicu_*`, `omop_*` | RNN, Transformer, RETAIN, StageNet | AutoImprover | not yet |
| EHRSHOT (15 tasks) | `ehrshot_*` | RNN, Transformer, RETAIN, StageNet | AutoImprover | not yet |
| YAIB (5 tasks) | `yaib_mimic3_*`, `yaib_eicu_*`, `../yaib_mimic4_*` | RNN | not yet | not yet |

## What is missing, and why

- **CLMBR and HFEHRFoundationModel** read each patient's raw events
  (`EHRFoundationModelTask`), but `ModelBenchmark` gives every model of a task file the
  same input. They can be added once a model can choose its view of a task (BTY-77).
- **LLMEHREncoder** reads text (`EHRTextSerializationTask` around another task), which a
  task file can't describe yet. It runs from Python.
- **The other models on the YAIB tasks** can't read the YAIB input format yet (#1590).
