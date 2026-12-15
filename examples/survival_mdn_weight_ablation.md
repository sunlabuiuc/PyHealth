# Survival MDN mixture-weight ablation on SUPPORT

The experiment compares fixed uniform weights, a single learned weight vector,
and patient-specific weights. The component means and scales depend on patient
features in all three cases. This complements the existing softplus versus
exponential transformation example.

Run a synthetic smoke test from the repository root:

```bash
python examples/support_time_to_event_survival_mdn.py --synthetic --epochs 2 --seeds 0 --hidden-sizes 32 --output-dir output/weight-smoke
```

For the 18-run comparison, use the `data/support` directory from the
[authors' released archive revision](https://github.com/XintianHan/Survival-MDN/tree/71c61f649f3c8784fe13b092b38e0cbb3a184dbd/data/support):

```bash
python examples/support_time_to_event_survival_mdn.py --data-dir /path/to/Survival-MDN/data/support --output-dir output/support-weights
```

Each sweep requires a fresh output directory. The adapter reads the released
train, validation, and test partitions for split 1 in archive order. It uses
the preprocessed features as released and adds 0.001 once to the released
durations before converting to float32. The manifest hashes the bytes loaded.

The default comparison uses widths 32 and 64, seeds 0, 1, and 2, three hidden
layers, five components, softplus time mapping, and the upstream reference head
initialization. Adam uses learning rate 0.001 and gradient norm cap 100. The
training budget is 100 epochs with validation NLL selection and patience 10.
All modes see the same partition and seeded batch order. A singleton final
batch is dropped if present because the upstream model uses BatchNorm.

The held-out metrics reuse the historical SUPPORT evaluator, with test-cohort
censoring Kaplan–Meier weights and 1,000 integration points per cutoff. The
primary cutoff is 1e-8 and IBS is the primary outcome. Columns `c`, `c2`, and
`c4` denote time-dependent concordance at cutoffs 1e-8, 0.2, and 0.4. IBS and
IBLL use the same suffix convention. The output includes per-seed results,
parameter counts, training times, aggregate statistics, and paired differences.

## Recorded results on the upstream model

The [18 per-seed runs](survival_mdn_results/weight_ablation/runs.csv),
[summary](survival_mdn_results/weight_ablation/summary.csv),
[matched differences](survival_mdn_results/weight_ablation/matched_differences.csv),
and [manifest](survival_mdn_results/weight_ablation/run_complete.json) are from
a clean checkout of `80f4c80a` with PyTorch 2.15.0. A second full run reproduced
all per-seed values apart from elapsed time.

| Hidden width | Patient minus shared mean IBS | Patient IBS wins vs shared | Patient minus uniform mean IBS | Patient IBS wins vs uniform |
| --- | ---: | ---: | ---: | ---: |
| 32 | −0.00038 | 2 of 3 | −0.00031 | 2 of 3 |
| 64 | −0.00192 | 3 of 3 | −0.00139 | 2 of 3 |

The width-32 IBS difference against shared weights was small relative to the
variation across seeds (paired standard deviation 0.00056). At width 64,
patient-specific weights lowered IBS against shared weights for all three
seeds. The comparison covers one data split.

The [native SUPPORT2 notebook](survival_mdn_support2.ipynb) demonstrates the
same comparison through PyHealth's existing `Support2Dataset` and
`SurvivalTimeToEventSupport2` task. Its synthetic outcomes are independent of
the features. The archived [team-branch experiment](https://github.com/amartinez1224/PyHealth/pull/7)
used an earlier implementation, architecture and weight initialization.
