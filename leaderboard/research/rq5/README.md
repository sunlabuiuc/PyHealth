# Validate an RQ5 reproduction experiment

Use one YAML file per cited experiment. Group metrics only when they describe
the same cohort, task, split and fitted checkpoint. From a checkout with
PyHealth installed, run

```sh
python -m pyhealth.reproductions experiment.yaml --validate-only
```

Only validate trusted files. Resolving a model path imports Python code.
The command prints the paper title and exits with status zero when the binary
preflight passes. An invalid file or unsupported output returns a nonzero status.

## Validation example

Save this synthetic configuration as `experiment.yaml`. The citation and scores
are fictional. The real class names let you check the configuration without
downloading data.

```yaml
paper:
  title: "Synthetic binary study"
  citation: "Example A. Synthetic binary study. Example Journal. 2025;1:1–5."
  locator: "Table 1"
  dataset: "Synthetic cohort"
  task: "Binary outcome prediction"
  metrics:
    - name: roc_auc
      reported_value: 0.84
    - name: pr_auc
      reported_value: 0.52

controls:
  dataset: PhysioNet2012Dataset
  task: PhysioNet2012Mortality
  split:
    strategy: patient
    ratios: [0.8, 0.1, 0.1]
  seeds: [42, 1337]
  deviations:
    - "The configured cohort differs from the fictional study cohort."

reproduction:
  model: pyhealth.models.rnn.RNN

baseline:
  model: logistic_regression
```

## YAML fields

All four sections are required. Use unique keys and nonblank text.

| Field | Meaning |
| --- | --- |
| `paper.title`, `paper.citation` | Published title and full reference, including a DOI or stable URL when available. |
| `paper.locator` | Optional table, row or figure identifying the claim. |
| `paper.dataset`, `paper.task` | Descriptions from the paper. |
| `paper.metrics` | Nonempty list of mappings, each with a unique PyHealth `name` and finite numeric `reported_value` on the scorer’s scale. |
| `controls.dataset`, `controls.task` | Public class names exported by `pyhealth.datasets` and `pyhealth.tasks`. The task must support construction without arguments. |
| `controls.split.strategy` | Required. Only `patient` is supported. |
| `controls.split.ratios` | Exactly three finite positive fractions in train, validation, test order. Their sum must be within 0.000001 of 1. |
| `controls.deviations` | Optional list of nonblank descriptions of differences from the paper. An empty or omitted list means no deviations were recorded. |
| `controls.seeds` | Nonempty list of distinct integers from 0 through 4294967295. |
| `reproduction.model` | Fully qualified public class path to a PyHealth BaseModel subclass. |
| `baseline.model` | `logistic_regression` for LogisticRegression or `gru` for RNN with `rnn_type` set to `GRU`. |

The validator rejects scalar splits, missing ratios and unknown fields. Keep
local paths and device settings outside the YAML. If a study specifies official
folds, wait for a compatible split strategy instead of substituting random
patient partitions.

Check the citation, cohort, metric definition and scale manually. For instance,
binary `pr_auc` uses average precision. A paper reporting a percentage must be
converted to the corresponding fraction for a scorer returning fractions.

## What a pass means

The validator resolves the targets, inspects a single binary task output and
calls the registered scorer on synthetic labels and probabilities. Both roles
share the metric names in paper order. Probe scores are discarded.

This version only supports validation. It does not load the cohort, instantiate
models, train or write benchmark results. Model input compatibility, split
membership and agreement with the paper still require separate checks.
