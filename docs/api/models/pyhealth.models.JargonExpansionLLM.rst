pyhealth.models.JargonExpansionLLM
==================================

Clinical jargon expansion with a Hugging Face causal language model, following
the MedLingo evaluation of Jia, Sontag and Agrawal (2025): greedy decoding on
the raw prompt, string-match scoring with an optional judge, and a
sequence-probability confidence score for calibration analysis. Use it with
:doc:`../tasks/pyhealth.tasks.ClinicalJargonExpansion`.

.. autoclass:: pyhealth.models.JargonExpansionLLM
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.models.jargon_expansion_llm.jargon_expansion_metrics

.. autofunction:: pyhealth.models.jargon_expansion_llm.first_mention

.. autofunction:: pyhealth.models.jargon_expansion_llm.strip_leading_filler

.. autofunction:: pyhealth.models.jargon_expansion_llm.expansion_matches

.. autofunction:: pyhealth.models.jargon_expansion_llm.normalize_expansion
