pyhealth.models.LLMCodeTransfer
===============================

.. currentmodule:: pyhealth.models

Overview
--------

LLMCodeTransfer (`Kirchler et al., npj Digital Medicine 2026 <https://doi.org/10.1038/s41746-026-02363-5>`_;
reference repository `mkirchler/grasp <https://github.com/mkirchler/grasp>`_)
enables EHR predictive models to transfer zero-shot across disparate medical
coding systems (such as ICD-9, ICD-10, OMOP, and ATC) by representing clinical
concepts in a shared, frozen LLM text-embedding space.

Instead of training random per-code embedding tables from scratch,
:class:`~pyhealth.models.LLMCodeTransfer`:

1. **Encodes medical concepts via LLM text vectors**: Maps codes from any
   vocabulary to precomputed semantic vectors via
   :class:`~pyhealth.models.LLMCodeEmbedding`, loaded from files or any user
   text encoder with :func:`~pyhealth.models.load_llm_code_embeddings` and
   :func:`~pyhealth.models.build_llm_code_embeddings`.
2. **Encodes continuous clinical measurements**: Adds optional 1D and 2D
   sinusoidal encodings (:class:`~pyhealth.models.PositionalEncoding1D`,
   :class:`~pyhealth.models.PositionalEncoding2D`) for patient age and numeric
   values.
3. **Models event sets with a Pre-LN Transformer**: Applies a Pre-LN Set
   Transformer with stochastic depth (``DropPath``), optional ``LayerScale``,
   and padding-aware attention over clinical events.
4. **Transfers zero-shot across vocabularies**: Transfers all trained
   Transformer and head weights to another dataset's coding system via
   :meth:`~pyhealth.models.LLMCodeTransfer.transfer_to_dataset` without
   requiring manual ontology crosswalks.

API Reference
-------------

.. autofunction:: pyhealth.models.load_llm_code_embeddings

.. autofunction:: pyhealth.models.build_llm_code_embeddings

.. autoclass:: pyhealth.models.PositionalEncoding1D
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.PositionalEncoding2D
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.LLMCodeEmbedding
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.LLMCodeTransfer
    :members:
    :undoc-members:
    :show-inheritance:
