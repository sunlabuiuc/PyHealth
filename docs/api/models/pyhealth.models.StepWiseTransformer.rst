pyhealth.models.StepWiseTransformer
===================================

Step-wise feature embeddings and a transformer for heterogeneous clinical
time series, from Kuznetsova et al., `On the Importance of Step-wise
Embeddings for Heterogeneous Clinical Time-Series
<https://proceedings.mlr.press/v225/kuznetsova23a.html>`_ (ML4H 2023).

The paper contrasts feeding a raw concatenation of heterogeneous features at
each step (or one linear projection of it) with embedding each feature at
each time step as its own token before the temporal model: vitals, labs and
demographics have different units and different missingness, which one shared
step vector has to absorb. ``StepWiseEncoder`` covers the identity and linear
step inputs (``"backbone"`` and ``"raw"``) and the per-feature tokenizers
(``"direct"`` and ``"grouped"``), and ``StepWiseTransformer`` mixes the
resulting step embeddings afterwards, so the sequence model never has to
reconstruct a step from scratch. This implementation is an independent
reimplementation for PyHealth's dense tensors, written with reference to the
authors' MIT-licensed code
(https://github.com/ratschlab/clinical-embeddings).

Inputs
------

Each sample carries dense tensors, not code sequences:

.. list-table::
   :header-rows: 1
   :widths: 25 20 55

   * - Key (default)
     - Shape
     - Meaning
   * - ``measurements``
     - ``[T, F]``
     - Measurements at each of ``T`` time steps for ``F`` features, with
       unobserved entries set to 0. Callers may forward-fill the values (the
       companion example does); the mask still marks the filled cell
       unobserved (0).
   * - ``observed``
     - ``[T, F]``
     - Observation mask: **1 = observed, 0 = missing**
   * - ``static``
     - ``[S]``
     - Optional static features (demographics, admission values)

A batch stacks these into ``measurements [B, T, F]``, ``observed [B, T, F]``
and ``static [B, S]``; the label is ``[B, 1]`` for a binary task. The mask
polarity is the one used throughout the model: 1 means observed. The tokenizer
builds the token of feature ``f`` as
``value * weight[f] + bias[f] + mask * observed[f]``, where ``observed[f]`` is
an **observation** embedding: an observed cell gets it added, an unobserved
cell keeps ``value * weight[f] + bias[f]`` alone. A value may be forward-filled
while its mask stays 0, so the fill changes only the value term and the cell
does not get the observation embedding: the model can still tell a filled or
missing cell from an observed one. An all-missing step is still well defined
(no NaN, no padding mask needed). The ``"backbone"`` and ``"raw"`` modes do
not tokenize per feature; they consume the concatenated values and mask
directly.

Outputs are ``logit [B, 1]`` and ``y_prob [B, 1]``. When the label key is in
the batch, the model also returns the scalar ``loss`` and ``y_true``.

Modes and aggregation
---------------------

``mode`` selects the step-wise encoder (the default is ``"direct"``, which
needs no ``groups``):

* ``"backbone"``: the step input is ``concat(values, mask)`` passed through
  unchanged, an identity embedding of width ``2F``. This mirrors the paper's
  Backbone with an identity embedding layer and the hidden size set to the
  input width, so ``embedding_dim`` must equal ``2 * num_features``.
* ``"raw"``: one linear layer over the concatenated values and mask,
  ``2F -> D``. The paper's "+ linear embedding" arm with the observation mask
  concatenated to the values.
* ``"direct"``: a feature tokenizer followed by an FT-Transformer per time
  step, which lets features interact inside a step; the paper's "+ FTT
  embedding" arm.
* ``"grouped"``: one tokenizer and transformer per feature group, as in the
  authors' ``Splitted_Embedding``; the paper's "+ FTT: organ groups" arm.
  Pass ``groups`` as a dict from group name to feature indices; the indices
  must be disjoint and cover every feature. ``aggregation`` merges the group
  summaries: ``"attention"`` (the paper's CLS-token transformer over group
  tokens, the default), ``"mean"``, or ``"concat"`` (a linear projection of
  the concatenated group summaries). Set ``share_group_encoder=True`` to keep
  each group's tokenizer and CLS token but share one transformer encoder
  across groups: a lower-capacity variant that is not in the paper.

The encoder is followed by a learned positional embedding, a transformer
over the time axis, mean pooling, and, when ``static_key`` is not ``None``,
a static branch (``LayerNorm``, ``Linear`` and ``ReLU``) whose output is
concatenated with the pooled embedding before the output layer. There is no
minimum batch size: the static branch uses no batch statistics.

Limitations
-----------

* One prediction is made per stay: the step embeddings are mean-pooled, so
  the model does not emit per-step risk scores.
* ``"grouped"`` mode has more parameters than ``"raw"``, ``"backbone"`` and
  ``"direct"``: every group gets its own transformer, plus the attention or
  concat aggregation. It is the most expensive mode on many small groups;
  ``share_group_encoder=True`` reduces it to one shared transformer.
* The number of time steps is fixed from the dataset's first sample. A
  forward pass may use fewer steps but not more.
* ``static_key`` defaults to ``"static"``, so the dataset must have a
  ``static`` input field; pass ``static_key=None`` for datasets without one
  (the static branch is then dropped and the head takes ``D`` inputs).
* ``aggregation`` is validated even outside ``"grouped"`` mode, which does not
  use it, so an invalid value raises there too.
* The model expects dense, padded ``[T, F]`` tensors. Irregular event streams
  must be binned or padded before they reach it.

Example
-------

.. code-block:: python

    import torch

    from pyhealth.datasets import create_sample_dataset, get_dataloader
    from pyhealth.models import StepWiseTransformer

    samples = [
        {
            "patient_id": f"p{i}",
            "measurements": torch.zeros(4, 6),
            "observed": torch.zeros(4, 6),
            "static": torch.ones(3),
            "mortality": i % 2,
        }
        for i in range(4)
    ]
    dataset = create_sample_dataset(
        samples=samples,
        input_schema={
            "measurements": "tensor",
            "observed": "tensor",
            "static": "tensor",
        },
        output_schema={"mortality": "binary"},
    )
    model = StepWiseTransformer(
        dataset=dataset,
        mode="grouped",
        groups={"vitals": [0, 1, 2], "labs": [3, 4], "demographics": [5]},
        embedding_dim=8,
        heads=2,
    )
    batch = next(iter(get_dataloader(dataset, batch_size=2)))
    output = model(**batch)
    print(output["y_prob"].shape)  # torch.Size([2, 1])

A companion end-to-end example on PhysioNet 2012 is available at
``examples/physionet2012_mortality_stepwise_embedding.py`` (results in its
docstring).

API Reference
-------------

.. autoclass:: pyhealth.models.StepWiseTransformer
    :members:
    :undoc-members:
    :no-inherited-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.StepWiseEncoder
    :members:
    :undoc-members:
    :no-inherited-members:
    :show-inheritance:
