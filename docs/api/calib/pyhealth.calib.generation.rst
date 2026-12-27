pyhealth.calib.generation
=========================

Conformal methods for generative models. They work on sampled outputs, so any generator,
local or behind an API, can be used.

.. autoclass:: pyhealth.calib.generation.ConformalLanguageModeling
   :members:

.. autoclass:: pyhealth.calib.generation.GenerationRecord
   :members:

.. autofunction:: pyhealth.calib.generation.length_normalized_quality

.. autofunction:: pyhealth.calib.generation.jaccard_similarity

.. autofunction:: pyhealth.calib.generation.rouge_l

ConformalFactuality
-------------------

.. autoclass:: pyhealth.calib.generation.ConformalFactuality
   :members:
   :show-inheritance:

FixedClaimThreshold
-------------------

.. autoclass:: pyhealth.calib.generation.FixedClaimThreshold
   :members:
   :show-inheritance:

KeepAllClaims
-------------

.. autoclass:: pyhealth.calib.generation.KeepAllClaims
   :members:
   :show-inheritance:
