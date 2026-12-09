pyhealth.models.SHyRepro
========================

Self-Explaining Hypergraph Neural Network for next-visit diagnosis prediction.

This is a second, separate reproduction of SHy (Yu et al., CHIL 2025).
PyHealth's main implementation is :class:`pyhealth.models.SHy`; use that one
unless you need what is listed below. ``SHyRepro`` was written independently
from the paper and then compared line by line with the authors' released code.
It is kept as its own class so that the two reproductions can be run side by
side as a check on each other, and so that the results reported with it stay
reproducible. On MIMIC-III the two reach about the same test Recall@20 (.36).

What ``SHyRepro`` has that ``SHy`` does not:

- ``prediction_activation``: softmax (the paper) or sigmoid per-phenotype
  predictions.
- ``embedding_init_std``: the spread of the starting code-embedding weights.
  The authors' code uses N(0, 1); N(0, 0.02) costs about 2.9 points of
  Recall@20.
- ``phenotype_code_chunk_size``: scores phenotype masks in chunks of codes to
  limit memory, without changing results.

.. autoclass:: pyhealth.models.shy_repro.SHyRepro
    :members:
    :undoc-members:
    :show-inheritance:
