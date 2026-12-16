pyhealth.tasks.KnowRareICUMortalityEICU
=======================================

ICU mortality from the first 24 hours of the ICU stay on eICU-CRD, with each
stay's primary ICD condition (within the observation window), for KnowRare
(Zhu et al., npj Digital Medicine 2025). Reuses the cohort and features of
:class:`~pyhealth.tasks.YAIBMortalityEICU`. Pairs with
:class:`~pyhealth.models.KnowRare` (pass ``visit_key="stay_id"`` to
:meth:`~pyhealth.models.knowrare.ConditionKnowledgeGraph.from_samples`
because eICU diagnoses are keyed per ICU stay and ``from_samples`` keeps
only the first sample's diagnoses per ``visit_key`` for co-occurrence);
:func:`~pyhealth.tasks.knowrare_mimic4.select_rare_conditions` applies the
paper's rule for choosing the rare conditions to evaluate.

.. autoclass:: pyhealth.tasks.KnowRareICUMortalityEICU
    :members:
    :undoc-members:
    :show-inheritance:
