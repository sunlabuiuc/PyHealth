# BTY-119 synthetic smoke test

This is **not a result on MIMIC-IV patients** and must not enter the RQ7
scientific model comparison. The directory is deliberately named
`synthetic_mimic4`, not `mimic4`. All 100 subjects are artificial schema
fixtures with a deliberately weak synthetic association in WBC values;
the scores are pipeline smoke tests, not clinical conclusions. No
credentialed or real patient data was accessed. Only aggregate outputs of
real runs are included. The analysis report's `mimic4/cauti` key is separate.

Executed in a checkout of the public task-views branch #1590 at
`51d8c6b175cfb1830d2ac65156844050bdc1b5b3`, plus the task code:
- benchmark run source commit `73fa12d341d28755858fb1b2eac8409bca58280b`
  (local verification commit),
- four-view check source commit `998b10c6dc500ec6ab3c74f5ac629f17beba85d5`
  (local verification commit, same task and an additional CLI verification).

Reproduce on #1590 plus this change, once the dependency is merged:

```bash
python -m unittest -v tests.core.test_cauti
python examples/clinical_tasks/cauti_mimic4.py --output-dir /tmp/cauti-demo --epochs 3
python examples/clinical_tasks/cauti_mimic4.py --output-dir /tmp/cauti-demo --verify-views-only
```

Environment: Python 3.12, PyTorch 2.16.0+cpu, Polars 2.2.0, litdata 0.2.76,
NumPy/scikit-learn installed in the local environment. CPU; patient-level
splits 0.8/0.1/0.1; fixed seeds 42, 1337, 2024. The synthetic smoke runner
uses real `MIMIC4EHRDataset`, `BaseDataset.set_task`, `ModelBenchmark`, and the
logistic-regression model. The reported mean/std are the harness's outputs
over all three seeds (including poor results). The third command verifies
all four actual processors with shared patient-level split, identical label
rosters, and no overlap between train, validation and test in each seed.

The current PR is deliberately targeted to master, with the dependency on
#1590 explicitly declared. This aggregate-only smoke result does not validate
clinical label sensitivity/specificity, foundation-model tokenizer coverage,
full model-family experiments, or the RQ7 clinical ranking. Those require
the completed task-views and RQ7 harness changes, clinical review of the proxy,
and an authorized data holder's run.
