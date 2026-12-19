pyhealth.models.CLIPWordProbe
=============================

Agarwal, Semenov and Lotter (2023) describe
`a linear combination of words <https://proceedings.mlr.press/v225/agarwal23a.html>`_
that approximates a binary image classifier. Fit the bias-free probe on
training vectors from :class:`~pyhealth.tasks.ISIC2020Embeddings` and supply
text vectors from the same encoder pair. The fitted word coefficients
describe the whole classifier. The cosine measures how closely their
weighted sum follows the original direction. An individual coefficient
depends on the other words in the dictionary.

.. autoclass:: pyhealth.models.CLIPWordProbe
    :members:
    :show-inheritance:

The example in ``examples/isic2020_melanoma_clip_word_probe.py`` runs
offline on simulated features by default. Use its companion Markdown
guide for dataset attribution, real-image setup and ablations.
