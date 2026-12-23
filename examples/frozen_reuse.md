# Reuse frozen training embeddings across patient splits

This CPU example uses a locally initialized CLMBR, a fixed dictionary and synthetic training windows. No checkpoint or data download is required. Use a new head for each experiment. Only embeddings are reusable. Run from the repository root in the configured PyHealth environment.

```python
from datetime import datetime

import torch

from pyhealth.benchmarks import LabelEfficiencySplit
from pyhealth.benchmarks.frozen_reuse import FrozenReuse
from pyhealth.datasets import create_sample_dataset
from pyhealth.models.clmbr import CLMBR, CLMBRConfig

torch.manual_seed(95)
schema = create_sample_dataset(
    [{"patient_id": str(i), "events": [], "label": i} for i in (0, 1)],
    input_schema={"events": "raw"}, output_schema={"label": "binary"},
)
vocab = [{"type": "code", "code_string": f"DX/{i}"} for i in range(21)]
model = CLMBR(
    schema, config=CLMBRConfig(vocab_size=21, hidden_size=8, intermediate_size=16,
                               n_heads=2, n_layers=1),
    dictionary={"vocab": vocab}, random_init=True, max_length=4, memoize=False,
).eval()

t = datetime(2020, 1, 1)
windows = [(f"p{i % 20:02}", str(i), t) for i in range(21)]


def load(i):
    patient, key, cutoff = windows[i]
    return dict(patient_id=patient, window_id=key, cutoff=cutoff,
                events=[(t, f"DX/{key}", None, None)] * (1 + i % 3))


# A constant revision is appropriate here because the synthetic view has no fit.
reuse = FrozenReuse(model, windows, load, lambda: b"synthetic/raw/v1")
for seed in (42, 1337):
    for fraction in (0.25, 1.0):
        split = LabelEfficiencySplit(seed=seed, fraction=fraction)
        count = 0
        for indices, vectors in reuse.training_batches(split, batch_size=5):
            assert vectors.shape == (len(indices), 8)
            # Pair only these indices with labels for this run's training head.
            count += len(indices)
        print(seed, fraction, count)
```

Expected training window counts in order are 4, 17, 4 and 16. Patient p00 has two windows. The test suite also exercises a tiny HFEHR BERT. Run `python -m unittest discover -s tests/core -p test_frozen_reuse.py -v`.

## Integration boundaries

Use the same complete, trusted window order and LabelEfficiencySplit as the task. The adapter reads patient membership metadata to compute the split and calls the loader only for selected training indices. Do not pass a prefiltered subset as the whole population. Supply unique window IDs, datetime cutoffs and chronological (time, code, value, unit) tuples. Add birth_datetime for age-dependent views. The loader must be deterministic and label-free. Check event availability and time zones upstream.

Keep the model in frozen evaluation mode and under exclusive control. The supported encoders are PyHealth CLMBRTransformer and HFEHRFoundationModel with BertModel. Provide an empty native memo and no disk cache. The adapter tokenizes selected windows, seeds the native frozen memo with validated hits for this batch only, calls the native frozen embedding method and restores the old memo. It does not accumulate vocabulary counters. Run vocabulary assessment separately. Never share a head, labels or fitted training statistics through this cache.

The state callback must return stable bytes describing the current task, feature pipeline, configuration and fitted artifacts including their fit population. Use native split-specific fitting before any learned preprocessing. Start a fresh scope if that state changes. A constant tag cannot verify a learned transformation. This adapter cannot independently certify the manifest, fitting history or deterministic behavior of custom hooks. Do not mutate the model or install behavior-changing hooks during use.

Only trusted in-process objects are supported. No disk persistence or concurrent use. Keep the cache and row indices private and release the instance when done. The vector budget is 4 bytes per dimension per retained row. Extra hashes, Python objects, metadata, active batches and model storage are outside that budget. At capacity, new rows bypass retention. Full encoder hashing per batch and repeated tokenization cost CPU time even on hits. Reduced encoder work does not establish faster end-to-end execution.


## Check the benchmark split grid

Run `python -m pytest -q -s tests/core/test_frozen_reuse.py -k protocol_grid`.
The test uses 125 synthetic patients, one window each, and both small randomly initialized encoders. For seeds 42, 1337 and 2024, the same 100 training patients within each seed contribute nested subsets of 1, 5, 10, 25 and 100 rows. Compare every embedding to uncached encoding on its training batch. The loader rejects any validation or test index for the current split. Across seeds an individual may change partitions. Only the fixed row-local transform can be reused. Do not carry a learned head or a fitted transform between splits.

The counts measure rows encoded. They exclude validation, testing, repeated input reads and the cost of verifying model weights. They cannot establish a runtime speedup for trained checkpoints.
