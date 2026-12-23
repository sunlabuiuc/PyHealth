# YAIB attribution checks (BTY-89)

From the repository root with PyHealth's dependencies installed:

```bash
python -m pytest -q tests/core/test_yaib_benchmark.py tests/core/test_yaib_regression_probe.py
python -m examples.interpretability.yaib_benchmark
```

The second command writes two aggregate files under
`leaderboard/research/rq2/synthetic_yaib/{mortality,creatinine}/stagenet/result.json`

Use `--output <directory>` for a separate run. The files identify the code revision,
seeds and checkpoint hashes. Compare scores and hashes on the same environment;
attribution times vary

This is a wiring check on 16 generated stays, not a MIMIC-IV result. The CLI
has no data path, external model or API key. It calls the actual PyHealth YAIB
tasks on generated events and uses their jagged processors. A local adapter
passes values, missingness indicators, unit intervals and explicit step masks
to StageNet. It requires the full hourly grid (0 through 24). The fixture uses
age and sex, with no height or weight measurements from later in the stay

## What is held fixed

- PatientSplit (70/10/20) groups repeat stays. Each seed (42, 1337, 2024)
  fits preprocessing on training patients. Three full-batch Adam updates
  produce one small CPU checkpoint per task and seed. Validation stays are
  reserved, not used for tuning
- Each method gets a copy of the same held-out features, without labels, and
  the harness checks the model state after attribution. It evaluates the
  original and perturbed predictions in the same row order
- RQ2's valid-only selector applies 1, 5, 10, 20 and 50% separately to each
  nonempty input key, with at least one cell per key. In this fixture even
  1% includes one of the two observed static values. Boundary draws are
  averaged within stays. Ablation sets standardized values to zero. Step
  masks, time, indicators and imputed cells stay fixed. This measures the
  effect of observed input cells, not removal of all forward-filled copies
  of a source measurement

## Reading the output

Mortality uses the existing comprehensiveness and sufficiency evaluator for
both predicted classes. A negative prediction reverses the ranking
and the direction of the probability drop. Accuracy is reported separately

The **provisional** kidney score ranks absolute attributions. The train-fitted
label processor converts predictions back to mg/dL before scoring. For each
stay, compare the original prediction with the prediction after removing the
top cells or keeping only those cells among eligible values. Average absolute
changes across stays. Larger removal and smaller retention changes indicate
greater sensitivity to the selected cells. Signed removal drop diagnoses
cancellation. Predictive MAE uses the true targets and is not a sensitivity score

The nine baselines reuse the planted-signal presets. SHAP and LIME assign one
score per dynamic hour and expand it across channels. These are grouped scores,
not independent per-channel estimates. GIM variants can coincide with their
unmodified counterparts when the model lacks the layers GIM replaces

`scripted_agent` drives the actual LLMAgentInterpreter with a deterministic
two-turn callback: request one input-times-gradient step, verify the observation,
then return the cached gradients. The direct Input x Gradient baseline is a
positive control and should match. A failed tool or fallback invalidates the run

Token counts estimate the scripted exchange, not billable usage. Seconds measure
the attribution call only, excluding training and perturbation scoring

The regression definition and final model scope are open questions in
[the draft](https://github.com/sunlabuiuc/PyHealth/pull/1932). These checks do
not establish the quality of a learned agent, compare tool ablations or populate
the main RQ2 table
