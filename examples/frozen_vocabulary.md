# Vocabulary coverage and frozen encoder reuse

From the repository root run this offline CPU check with the PyHealth dependencies installed.

```sh
python -m pytest -q tests/core/test_benchmark_vocabulary.py tests/core/test_frozen_view.py
```

The tests use the PyHealth CLMBR and HFEHR tokenizers on hand-built windows. Count each observed code once for distinct coverage and each occurrence once for event coverage. A code maps if at least one observed value maps. Track partial coverage separately. Compute these counts after checking the prediction cutoff and before model truncation. The caller must establish event availability and unit compatibility. A mapped code need not survive a context limit. Do not report zero coverage for an empty window or infer code coverage from text fragments.

## Reuse check

Four synthetic patients each have one training window. One fixed outer training fold is subsampled at 50% and 100% with two seeds. The two halves differ. Each smaller draw is nested in the full draw for that seed. A deterministic test backbone makes the number of encoded rows observable. The reference uses a fresh instance without a cache for every cell.

| Seed | Fraction | Mapped events / observed | Disk hits | Newly encoded |
| --- | --- | --- | --- | --- |
| 1 | 0.5 | 4/4 | 0 | 2 |
| 1 | 1 | 8/10 | 2 | 2 |
| 2 | 0.5 | 4/6 | 2 | 0 |
| 2 | 1 | 8/10 | 4 | 0 |

The full view maps three of four distinct codes. Of the eight mapped events, seven reach the encoder after truncation. These are fixture checks. They measure neither clinical performance nor wall time.

A second check uses a locally initialized one-layer BERT with no downloaded weights. It reuses two rows when the training view grows from two to four. It compares against a fresh forward pass and verifies that changes to a weight or a buffer are caught before any disk read.

## Limits

The example uses the existing PyHealth disk cache. It scopes each temporary directory to a fixed training fold, cutoff, frozen evaluation model and tokenizer. Its parameter and buffer snapshots are intended only for tiny CPU fixtures. They assume exclusive use and known code. Real runs need independently validated patient membership, fixed preprocessing, provenance, authorized storage and consistent model artifacts. Refit preprocessing, new folds, changed weights, fine-tuning or a changed cutoff require a fresh scope or uncached execution. No patient data, embeddings or caches are distributed.
