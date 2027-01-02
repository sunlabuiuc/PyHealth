pyhealth.tasks.TCGAPanCancerSurvivalPrediction
==============================================

Multimodal censored survival prediction for
:class:`~pyhealth.datasets.TCGAPanCancerDataset`. Survival time runs from
diagnosis to death or last follow-up, with ``duration`` and ``event``
returned as ``"tensor"`` outputs, the convention used by
:class:`~pyhealth.models.SurvivalMDN`. Feature groups are the paper's
one-hot demographics and cancer type, raw RNA-seq expression and pathology
report text; numeric groups can be concatenated into one ``features``
vector. The task also produces fixed-horizon mortality labels (for example
1, 3 or 5 years), skipping patients censored before the horizon.

Unlike :class:`~pyhealth.tasks.TCGASurvivalPrediction`, which takes a cached
BulkRNABert embedding, this task works from raw GDC data and adds the
clinical and text modalities.

Reproduces the label definition of Song et al., "Multimodal Cancer Modeling
in the Age of Foundation Model Embeddings", ML4H 2025
(https://arxiv.org/abs/2505.07683).

.. autoclass:: pyhealth.tasks.TCGAPanCancerSurvivalPrediction
   :members:
   :undoc-members:
   :show-inheritance:
