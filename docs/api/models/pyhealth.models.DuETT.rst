pyhealth.models.duett.DuETT
===========================

DuETT alternates attention over measurement types and time bins. The visit
extension uses the same encoder for the current ICU stay and the earliest
ICU stay from each eligible prior admission. The classifier can use the
current stay alone, mean-pooled history, or cross-attention over prior stays.

Use a PyHealth sample dataset with tensor inputs and one binary label.
Each stay has values and observation counts in ``x_ts``, static features in
``x_static``, and bin ends in days in ``times``. Visit models also take
``history_ts``, ``history_static``, ``history_times``, and ``history_mask``.
An empty history yields zero context.

Given a dataset and a labeled batch:

.. code-block:: python

    import torch
    from pyhealth.models.duett import DuETT

    model = DuETT(dataset, n_features=2, static_dim=3, n_bins=4,
                  model_kind="attention", num_heads=2, pos_frac=0.25)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    model.train()
    optimizer.zero_grad()
    model(**batch)["loss"].backward()
    optimizer.step()

Both commands train all four configurations from random initialization:

.. code-block:: bash

    # Synthetic data, 3 epochs by default
    python examples/mimic4_mortality_duett.py

    # MIMIC-IV Demo, using your own preprocessed NPZ splits
    python examples/mimic4_mortality_duett.py \
        --data-dir /path/to/processed_data --epochs 30

References
----------

Model architecture:** Labach et al. (2023),
  `DuETT: Dual Event Time Transformer for Electronic Health Records
  <https://proceedings.mlr.press/v219/labach23a.html>`_.
  `DuETT reference implementation <https://github.com/layer6ai-labs/DuETT>`_.

Preprocessing reference:** Harutyunyan et al. (2019),
  `Multitask learning and benchmarking with clinical time series data
  <https://doi.org/10.1038/s41597-019-0103-9>`_.
  `MIMIC-III benchmark code <https://github.com/YerevaNN/mimic3-benchmarks>`_.

.. autoclass:: pyhealth.models.duett.DuETT
    :members:
    :show-inheritance: