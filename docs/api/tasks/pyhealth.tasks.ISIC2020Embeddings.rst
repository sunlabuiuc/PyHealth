pyhealth.tasks.ISIC2020Embeddings
=================================

Use frozen features with :class:`~pyhealth.datasets.ISIC2020Dataset` instead
of decoding JPEGs on every run. The image identifier indexes the feature
cache. The patient identifier determines the split. Create the mapping with
a fixed pretrained encoder before fitting a classifier on training data only.
The default task requires full coverage. For a selected cohort, specify
``subset=True`` and verify the returned IDs against the selection.

.. autoclass:: pyhealth.tasks.ISIC2020Embeddings
    :members:
    :show-inheritance:

See :class:`~pyhealth.models.CLIPWordProbe` for a binary classifier with
text-based explanations.
