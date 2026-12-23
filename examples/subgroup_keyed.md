# One evaluation, two subgroup AUROC summaries

From the repository root with the subgroup metrics and example installed in
the checkout, run the following commands.

```sh
python -m examples.subgroup_keyed
python -m unittest discover -s tests/core -p 'test_subgroup_keyed.py' -v
```

Four synthetic OMOP patients each contribute two scored visits. Each batch
contains a single class. Matching labels cannot detect a swap inside a batch.
The global AUROC is 12/16. Both groups rank all four positive-negative pairs
correctly, giving a minimum of 1 and a gap of 0. Requiring three distinct
patients per class in each group makes both seed metrics unavailable. Global
scores remain intact. These toy settings do not define an eligibility policy.

For one binary endpoint and seed, keep a private one-to-one map from opaque
handles to canonical (patient_id, stay_id, as_of) strings. Build it before
batching. Do not feed handles or group attributes into the predictor. Carry
each handle through every gather that acts on the corresponding probability
and label. Capture the handles with Trainer.inference additional_outputs
during Trainer.evaluate. Pass scalar vectors and the two key streams to
keyed_run, then pass one such run per seed to with_sex_auroc_gap.

The example checks the gather independently with a Python sort of unique toy
inputs. Only the toy predictor has this known ordering. Do not infer identity
from real scores. A real adapter needs an audited independent record of the
actual gather, including tie handling and any processor reordering. A copied
echo or the same wrong permutation on both channels can defeat agreement
checks. Without an independent record, retain only the global evaluation.
Do not log the traces, keys, side table or returned run. Predeclare thresholds,
inclusion and support rules. Keep rows from different evaluations separate.
