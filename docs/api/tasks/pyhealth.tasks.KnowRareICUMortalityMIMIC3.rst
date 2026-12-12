pyhealth.tasks.KnowRareICUMortalityMIMIC3
=========================================

ICU mortality from the first 24 hours of the ICU stay on MIMIC-III, with each
stay's primary ICD-9 condition, for KnowRare (Zhu et al., npj Digital Medicine
2025). It is the MIMIC-III counterpart of the paper's eICU ICU-mortality task
(the paper evaluates post-discharge 30-day readmission and 90-day mortality on
MIMIC-III) and reuses the cohort and features of
:class:`~pyhealth.tasks.YAIBMortalityMIMIC3`. Pairs with
:class:`~pyhealth.models.KnowRare`;
:func:`~pyhealth.tasks.knowrare_mimic4.select_rare_conditions` applies the
paper's rule for choosing the rare conditions to evaluate.

.. autoclass:: pyhealth.tasks.KnowRareICUMortalityMIMIC3
    :members:
    :undoc-members:
    :show-inheritance:
