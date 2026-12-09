pyhealth.models.MultimodalMIMIC
===============================

MultimodalMIMIC: prediction from irregular clinical time series and
irregularly timed clinical notes (`Zhang et al., ICML 2023
<https://arxiv.org/abs/2210.12156>`_). Multi-time attention (mTAN) aligns both
modalities onto a regular time grid, a gate mixes the irregular time-series
representation with a forward-filled regular one, and interleaved self- and
cross-modal Transformer layers fuse the two modalities. Without a note feature
in the dataset, the model runs on time series alone. Observation and note
timestamps must be normalized to ``[0, 1]`` over the prediction window (e.g.
hours / 48 for 48-hour in-hospital mortality). See
``examples/multimodal_mimic_example.py``.

.. autoclass:: pyhealth.models.MultimodalMIMIC
    :members: forward
    :show-inheritance:

.. autoclass:: pyhealth.models.MultimodalMIMICLayer
    :members: forward
    :show-inheritance:

.. autofunction:: pyhealth.models.multimodal_mimic.forward_fill_impute

.. autoclass:: pyhealth.models.multimodal_mimic.TimeEmbedding
    :show-inheritance:

.. autoclass:: pyhealth.models.multimodal_mimic.MultiTimeAttention
    :show-inheritance:

.. autoclass:: pyhealth.models.multimodal_mimic.GateMLP
    :show-inheritance:

.. autoclass:: pyhealth.models.multimodal_mimic.UnimodalTransformerEncoder
    :show-inheritance:

.. autoclass:: pyhealth.models.multimodal_mimic.CrossModalTransformerEncoder
    :show-inheritance:

.. autoclass:: pyhealth.models.multimodal_mimic.MAGGate
    :show-inheritance:

.. autoclass:: pyhealth.models.multimodal_mimic.OuterFusion
    :show-inheritance:
