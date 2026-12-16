pyhealth.models.ClinicalJargonLLM
=================================

A frozen Hugging Face causal language model that expands clinical jargon,
reproducing the MedLingo experiments of `Jia, Sontag and Agrawal (CHIL 2025)
<https://arxiv.org/abs/2505.15024>`_. Prompts come from
:class:`~pyhealth.tasks.ClinicalJargonExpansion` and are completed with
greedy decoding. The model can list candidate senses from an
:class:`~pyhealth.models.clinical_jargon_llm.AbbreviationInventory` before
the prompt (retrieval), returns the geometric mean token probability of the
first answer as a confidence, and scores answers by normalized string match
with an optional LLM judge. See
``examples/medlingo_clinical_jargon_expansion_clinical_jargon_llm.py`` and
``examples/build_abbreviation_inventory.py``.

.. autoclass:: pyhealth.models.ClinicalJargonLLM
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.clinical_jargon_llm.AbbreviationInventory
    :members:

.. autoclass:: pyhealth.models.clinical_jargon_llm.PromptedJudge
    :members:

.. autofunction:: pyhealth.models.clinical_jargon_llm.jargon_metrics

.. autofunction:: pyhealth.models.clinical_jargon_llm.expected_calibration_error

.. autofunction:: pyhealth.models.clinical_jargon_llm.selective_accuracy

.. autofunction:: pyhealth.models.clinical_jargon_llm.is_correct
