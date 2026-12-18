# GBSG ablation study

This study examines the feature-selection penalty and nonlinear residual in
GRAFT. Each of five configurations was evaluated on three folds with seeds
42, 43 and 44, for 45 fits. The nine default-model fits are also reported in
the [baseline experiment](README.md). [results.json](results.json) contains
the full-precision measurements.

## Configurations

The full model uses gate penalties of 0, 0.001, 0.01 and 0.1. A fifth
configuration removes the residual network and keeps the default penalty 0.01.
Penalty zero disables the sparsity penalty but retains stochastic gates.
The linear-only model retains gates, local Kaplan-Meier imputation, ranking
loss and Cox calibration.

All configurations share the source cohort, split memberships, training-only
normalization, numeric seeds, optimizer settings, batch size, 1,000-epoch cap,
patience 8, calibration data and metric definitions described in the baseline
experiment. Checkpoint selection uses validation loss within each configuration.
Test results were not used to choose a configuration or change the defaults.
All arms retain the released sampler's interpolated S(c), rather than standard
step-KM evaluation, as explained in the [baseline setup](README.md#imputation-convention).
This convention is fixed across arms, not an additional ablation.

## Results

Values are means across nine fits. A hard-zero gate is exactly zero after
clamping. The separate count above 0.5 is descriptive and does not measure
how many features were removed.

| Configuration | C-index ↑ | IBS ↓ | Gates > 0.5 | Hard-zero gates | Epochs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Full, penalty 0 | 0.6687 | 0.1788 | 5.44 | 0 | 40.7 |
| Full, penalty 0.001 | 0.6684 | 0.1793 | 5.11 | 0 | 33.7 |
| Full, penalty 0.01 | 0.6676 | 0.1795 | 3.56 | 0 | 33.3 |
| Full, penalty 0.1 | 0.6486 | 0.1815 | 1.00 | 6 | 268.3 |
| Linear-only, penalty 0.01 | 0.6596 | 0.1834 | 2.78 | 0 | 40.7 |

Mean gate values are 0.5805, 0.5558, 0.5168, 0.1401 and 0.4899, respectively.
Across-fit sample standard deviations for C-index/IBS are 0.01365/0.00350,
0.01366/0.00386, 0.01387/0.00386, 0.01255/0.00362 and 0.01033/0.00369.

Paired changes below subtract the full model at penalty 0.01 on the same
seed/fold. Positive C-index and negative IBS changes indicate improvement.
Parentheses contain the sample standard deviation of the paired differences.

| Configuration | Δ C-index (SD) | Δ IBS (SD) | Better C-index / IBS |
| --- | ---: | ---: | ---: |
| Full, penalty 0 | +0.001091 (0.001259) | -0.000642 (0.001201) | 9/9, 9/9 |
| Full, penalty 0.001 | +0.000785 (0.000987) | -0.000222 (0.000221) | 9/9, 9/9 |
| Full, penalty 0.1 | -0.018948 (0.007636) | +0.002042 (0.001993) | 0/9, 2/9 |
| Linear-only, penalty 0.01 | -0.007980 (0.013873) | +0.003899 (0.002563) | 0/9, 0/9 |

## Interpretation

Weakening the penalty slightly improves C-index and IBS on this seven-feature
cohort while retaining larger gates. The improvements are small and do not
identify a generally optimal penalty; the default remains 0.01.

Penalty 0.1 zeroes six gates in every fit and lowers C-index in every paired
comparison. Mean IBS also increases. It runs for 170–325 epochs, compared with
21–52 at the default penalty. Since validation loss includes the penalty,
changes in stopping behavior are part of this comparison.

The linear-only model has lower C-index and higher IBS in all nine paired
comparisons. This supports using the residual model under the tested recipe.
However, removing the network changes initialization RNG consumption: identical
numeric seeds do not produce identical initial coefficients. The comparison
therefore does not isolate the residual with all shared initial weights fixed.

Repeated cross-validation reuses patients. The paired summaries are descriptive,
not independent replications or significance tests. The splitting, preprocessing
and calibration qualifications in the baseline report also apply here.

## Running the ablation

The example's `--ablation` option runs all five configurations with matching
partitions and preprocessing. From the repository root:

```sh
# Offline demonstration for one synthetic split.
python examples/gbsg_survival_graft.py --ablation --epochs 3 \
  --output-dir runs/graft-ablation-demo

# Real GBSG: repeat all three folds and seeds for the complete study.
for seed in 42 43 44; do
  for fold in 1 2 3; do
    python examples/gbsg_survival_graft.py --ablation \
      --gbsg-root /path/to/gbsg_csv --protocol graft-cv \
      --seed "$seed" --fold "$fold" --epochs 1000 --patience 8 \
      --output-dir "runs/graft-ablation-${seed}-${fold}"
  done
done
```

Use new output directories. Each configuration has its own `run.json`,
`results.json` and `graft.pt`; `ablation.json` collects all five configurations
for that seed/fold. The recorded study reused the baseline's nine fits, whereas
the command above recomputes them. Synthetic runs demonstrate execution only.

## Recomputing the summary statistics

The `runs` array in `results.json` is the source for the summaries; its
`aggregate` field is derived rather than a separate set of experiments.
Each arm has nine equally weighted seed/fold rows. Compute ordinary arithmetic
means and sample standard deviations (`ddof=1`, dividing by eight). Match each
row to `full_penalty_0.01` by **both seed and fold**, then subtract the baseline
before computing the paired mean and sample SD. Better-run counts use strictly
higher C-index or strictly lower IBS. Mean gate value is computed within each
run before averaging runs; hard-zero counts use exactly `gate == 0`.
Seed-level SD first averages the three folds within each seed, then takes the
sample SD of the three seed means. This is distinct from the nine-run SD.

From the repository root, the following standard-library-only command
recomputes the numeric summaries from all 45 recorded rows, without fitting
models or using the saved `aggregate` values:

```sh
python - <<'PY'
import json
from pathlib import Path
from statistics import mean, stdev

report = json.loads(Path("examples/graft_results/results.json").read_text())
runs = report["runs"]
baseline = {
    (r["seed"], r["fold"]): r
    for r in runs if r["arm"] == "full_penalty_0.01"
}
keys = {(seed, fold) for seed in (42, 43, 44) for fold in (1, 2, 3)}
assert set(baseline) == keys and len(runs) == 45
aggregate, details = {}, {}
for arm in dict.fromkeys(r["arm"] for r in runs):
    rows = [r for r in runs if r["arm"] == arm]
    assert len(rows) == 9 and {(r["seed"], r["fold"]) for r in rows} == keys
    aggregate[arm] = {}
    for metric in ("c_index", "ibs", "active_features", "gate_value_mean",
                   "epochs_completed"):
        values, deltas = [], []
        for row in rows:
            ref = baseline[row["seed"], row["fold"]]
            value = mean(row["gate_values"]) if metric == "gate_value_mean" else row[metric]
            reference = mean(ref["gate_values"]) if metric == "gate_value_mean" else ref[metric]
            values.append(value)
            deltas.append(value - reference)
        aggregate[arm][metric] = {
            "mean": mean(values), "run_sample_sd": stdev(values),
            "paired_delta_mean": mean(deltas),
            "paired_delta_sample_sd": stdev(deltas),
        }
    details[arm] = {
        "hard_zero_gates_mean": mean(sum(g == 0 for g in r["gate_values"]) for r in rows),
        "better_c_index": sum(r["c_index"] > baseline[r["seed"], r["fold"]]["c_index"] for r in rows),
        "better_ibs": sum(r["ibs"] < baseline[r["seed"], r["fold"]]["ibs"] for r in rows),
        "seed_mean_sd": {
            m: stdev(mean(r[m] for r in rows if r["seed"] == seed)
                     for seed in (42, 43, 44)) for m in ("c_index", "ibs")
        },
    }
print(json.dumps({"aggregate": aggregate, "table_details": details}, indent=2))
PY
```

Use the `full_penalty_0.01` summaries for the baseline README. Round C-index
and IBS means to four decimals, their run SDs to five, and paired means/SDs to
six for the tables above. The JSON preserves full precision. This command
prints the recalculated `aggregate` fields and additional table statistics;
it does not overwrite the recorded report or rerun experiments.

## Collecting new experiment rows

The recorded study used an external runner to capture each physical fit's
stdout/stderr and extract its epoch information from Trainer messages. The
shipped example does **not** save `epochs_completed` or `selected_epoch` in
`results.json` or `run.json`, and `Trainer.train` does not return those values.

| Row field | Source |
| --- | --- |
| `arm` | Derived from `run.json` config: `linear_only` and `reg_weight` |
| `seed`, `fold` | `run.json` config |
| `c_index` | `results.json` field `harrell_c_index` |
| `ibs`, `active_features`, `gate_values` | Same-named `results.json` fields |
| `hard_zero_gates` | Count of saved gate values equal to zero |
| `epochs_completed` | Largest `--- Train epoch-N` log index, plus one |
| `selected_epoch` | Last `New best loss score ... at epoch-N` index, plus one |

Trainer logs use zero-based epoch indices; the recorded tables use one-based
epoch numbers. Do not infer completed epochs from the configured cap or infer
the selected epoch from the final loss. Missing logs mean these two fields
cannot be reconstructed from the saved JSON files alone.

For this collection workflow, run one configuration per command and retain a
separate complete log for each fit. For example, from the repository root:

```sh
mkdir -p runs
python examples/gbsg_survival_graft.py \
  --gbsg-root /path/to/gbsg_csv --protocol graft-cv --seed 42 --fold 1 \
  --reg-weight 0.01 --epochs 1000 --patience 8 \
  --output-dir runs/full_penalty_0.01-seed42-fold1 \
  > runs/full_penalty_0.01-seed42-fold1.log 2>&1
```

Use a fresh output directory and log filename for every fit. Repeat for seeds
42/43/44, folds 1/2/3 and penalties 0/0.001/0.01/0.1; the fifth configuration
uses `--reg-weight 0.01 --linear-only`. The earlier `--ablation` command is
still a convenient way to run all five arms, but its combined log must not be
treated as a single fit by the collector below.

Adjust `run_dir` to the completed fit, then run:

```sh
python - <<'PY'
import json
from pathlib import Path
import re

run_dir = Path("runs/full_penalty_0.01-seed42-fold1")
metrics = json.loads((run_dir / "results.json").read_text())
config = json.loads((run_dir / "run.json").read_text())["config"]
text = Path(str(run_dir) + ".log").read_text()
epochs = [int(n) for n in re.findall(r"--- Train epoch-(\d+)", text)]
best = [int(n) for n in re.findall(r"New best loss score .*? at epoch-(\d+)", text)]
if not epochs or not best:
    raise ValueError("Missing epoch records: retain a complete per-fit Trainer log")
if config["protocol"] != "graft-cv":
    raise ValueError("This row collector expects the documented graft-cv protocol")
prefix = "linear" if config["linear_only"] else "full"
row = {
    "arm": f"{prefix}_penalty_{config['reg_weight']:g}",
    "seed": config["seed"], "fold": config["fold"],
    "c_index": metrics["harrell_c_index"], "ibs": metrics["ibs"],
    "active_features": metrics["active_features"],
    "gate_values": metrics["gate_values"],
    "hard_zero_gates": sum(g == 0 for g in metrics["gate_values"]),
    "epochs_completed": max(epochs) + 1,
    "selected_epoch": best[-1] + 1,
}
print(json.dumps(row, indent=2))
PY
```

This is the extraction used by the original experiment runners, expressed
without their machine-specific paths. It depends on the shown Trainer log
format and fails explicitly when the required messages are absent. Collect
one row per physical fit, with the nine baseline fits included only once,
into a `runs` array for the summary command above. Retain each new study's
source/protocol/version metadata rather than relabeling it as the recorded
study. The shipped example does not itself assemble the 45-row report.
Repeated folds share patients, so summaries remain descriptive, not
independent-replicate significance tests.
