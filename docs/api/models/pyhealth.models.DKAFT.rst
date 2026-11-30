pyhealth.models.DKAFT
===================================

Overview
--------

The Deep Kernel Accelerated Failure Time (DKAFT) model: an RNN feature extractor followed by a sparse variational Gaussian process (SVGP or PPGP) for uncertainty-aware time-to-event prediction, with support for right-censored data.
 
The feature extractor is built from PyHealth's RNN layer, and the Gaussian process, deep metric learning pre-training and survival function are implemented in plain PyTorch. Based on Wu et al., "Uncertainty-Aware Time-to-Event Prediction using Deep Kernel Accelerated Failure Time Models" (MLHC 2021).

Example and ablation
--------------------

To see an example and further explanation any ablations, see ``examples/mimic3_length_of_stay_dkaft.py``

API
---

.. autoclass:: pyhealth.models.dkaft.SparseGPLayer
    :members:
    :undoc-members:
    :show-inheritance:
 
.. autoclass:: pyhealth.models.DKAFT
    :members:
    :undoc-members:
    :show-inheritance:
 
.. autofunction:: pyhealth.models.dkaft.dkaft_loss
 
.. autofunction:: pyhealth.models.dkaft.snr_distance
 
.. autofunction:: pyhealth.models.dkaft.semihard_triplets
 
.. autofunction:: pyhealth.models.dkaft.mean_average_precision_at_r