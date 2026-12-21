CaMCheX image models
====================

These models adapt the imaging part of `CaMCheX <https://proceedings.mlr.press/v297/sloan26a.html>`_
for classification at the study level. The single view baseline uses one image
per study. The multi view model uses separate ConvNeXt encoders for frontal and
lateral images and fuses the encoded features with a Transformer. It can train
with view dropout to prepare for studies with missing images.

Both models use a simpler head and loss than the paper. They do not use patient
history, vital signs, or noisy student training.

Use the models with :class:`pyhealth.tasks.MIMICCXRStudyClassification`, or
with a dataset that provides the same inputs and a multilabel output. The view
codes are 1 for frontal, 2 for lateral and 0 for padding. The results have one
row per study, not one row per image.

.. autoclass:: pyhealth.models.CaMCheXSingleView
   :members:
   :show-inheritance:

.. autoclass:: pyhealth.models.CaMCheXMultiView
   :members:
   :show-inheritance:
