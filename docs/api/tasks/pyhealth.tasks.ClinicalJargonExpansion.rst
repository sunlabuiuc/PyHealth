pyhealth.tasks.ClinicalJargonExpansion
======================================

Open-ended expansion of clinical jargon on
:doc:`../datasets/pyhealth.datasets.MedLingoDataset`. The defaults reproduce the
one-shot prompts of Jia, Sontag and Agrawal (2025); ``shots=0`` and
``context=False`` give the zero-shot and term-only ablations.

.. autoclass:: pyhealth.tasks.clinical_jargon_expansion.ClinicalJargonExpansion
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.tasks.clinical_jargon_expansion.build_jargon_prompt

.. autofunction:: pyhealth.tasks.clinical_jargon_expansion.strip_demonstration

.. autofunction:: pyhealth.tasks.clinical_jargon_expansion.accepted_expansions_for
