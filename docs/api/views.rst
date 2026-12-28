Task Views
==========

**pyhealth.views** projects the lossless :mod:`pyhealth.data.records` emitted
by record-based tasks into model-specific input layouts. A view is chosen when
a task is applied with ``dataset.set_task(task, view=..., split=...)`` or
``create_sample_dataset(..., view=...)``; see :doc:`tasks`.

Built-in views
--------------

- :class:`~pyhealth.views.DenseView` (``"dense"``): padded ``(value, mask)``
  series tensors and dense static vectors for sequence models such as ``RNN``
  and ``Transformer``.
- :class:`~pyhealth.views.JaggedView` (``"jagged"``): packed hierarchical
  ``JaggedFeatureProcessor`` fields for ``RNN_V2`` and
  ``SequenceTransformerNetwork``.
- :class:`~pyhealth.views.TabularView` (``"tabular"``): fixed-width summary
  vectors for tabular models such as ``MLP``, ``XGBoostModel`` and
  ``LightGBMModel``.
- :class:`~pyhealth.views.EventView` (``"events"``): chronological
  ``(time, code, value, unit)`` events and ``birth_datetime`` for EHR
  foundation models such as ``HFEHRFoundationModel`` and ``CLMBR``.
- :class:`~pyhealth.views.LLMTextView` (``"llm_text"``): a serialized clinical
  ``prompt`` string.

All built-in views accept ``on_unsupported="error"`` (default) or
``"drop"``, ``drop_modalities`` for recursive record pruning,
``include_fields`` / ``exclude_fields`` and ``field_reducers``. A view fitted
without a split warns that validation/test samples shaped it; ``set_task``
requires a split for views that learn statistics or vocabularies.

API Reference
-------------

.. autoclass:: pyhealth.views.TaskView
    :members:
    :undoc-members:

.. autoclass:: pyhealth.views.ViewManifest
    :members:
    :undoc-members:

.. autoclass:: pyhealth.views.FieldPlan
    :members:
    :undoc-members:

.. autoclass:: pyhealth.views.DenseView
    :members:
    :undoc-members:

.. autoclass:: pyhealth.views.JaggedView
    :members:
    :undoc-members:

.. autoclass:: pyhealth.views.TabularView
    :members:
    :undoc-members:

.. autoclass:: pyhealth.views.EventView
    :members:
    :undoc-members:

.. autoclass:: pyhealth.views.LLMTextView
    :members:
    :undoc-members:

.. autoclass:: pyhealth.views.RuntimeVocab
    :members:
    :undoc-members:
