pyhealth.tasks.ClinicalJargonExpansion
======================================

Turns each MedLingo record into a cloze prompt ending in ``"<term> stands
for"``. ``shots`` (0 or 1) sets whether the paper's ``creat`` demonstration is
kept, and ``context`` sets how much clinical context the prompt keeps:
MedLingo's sentence, only "In a clinical note", or the bare term. See
:class:`~pyhealth.datasets.MedLingoDataset` and
``examples/medlingo_clinical_jargon_expansion_clinical_jargon_llm.py``.

.. autoclass:: pyhealth.tasks.ClinicalJargonExpansion
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.tasks.clinical_jargon_expansion.build_jargon_prompt

.. autofunction:: pyhealth.tasks.clinical_jargon_expansion.parse_medlingo_question
