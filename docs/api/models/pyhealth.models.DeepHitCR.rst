pyhealth.models.DeepHitCR
=========================

Competing-risks models that return the probability of each cause by a fixed horizon: a multinomial cause-specific hazard network, DeepHit with several risks and Neural Fine-Gray.

The two discrete-time models treat a duration past the last time cut (the longest training time) as falling in the last interval.

.. autoclass:: pyhealth.models.MultinomialHazardCR
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.DeepHitCR
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.NeuralFineGrayCR
    :members:
    :undoc-members:
    :show-inheritance:
