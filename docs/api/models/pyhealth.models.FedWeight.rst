pyhealth.models.FedWeight
===================================

FedWeight: federated learning that re-weights each source hospital's patients
toward a target hospital (`Zhu et al., npj Digital Medicine 2025
<https://doi.org/10.1038/s41746-025-01661-8>`_). The target fits a
:class:`~pyhealth.models.DensityVAE` and sends it to the sources; each source
weights its patients by their target-to-source density ratio, trains on that
weighted loss, and the target averages the sources' models as in FedAvg.

:class:`~pyhealth.models.FedWeight` is the predictor. Run the federated
training with :func:`~pyhealth.models.fedweight.train_fedweight`, on sites
split from one dataset such as
:class:`~pyhealth.tasks.FedWeightMortalityEICU`; ``reweight=False`` gives the
FedAvg baseline. See ``examples/fedweight_eicu.py``. For the paper's
cross-dataset experiment, training on eICU and testing on MIMIC-III, see
:class:`~pyhealth.tasks.FedWeightMortalityMIMIC3` and
``examples/fedweight_mimic3.py``.

.. autoclass:: pyhealth.models.FedWeight
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.DensityVAE
    :members:
    :show-inheritance:

.. autofunction:: pyhealth.models.fedweight.train_fedweight

.. autofunction:: pyhealth.models.fedweight.density_ratio_weights

.. autofunction:: pyhealth.models.fedweight.fedavg

.. autofunction:: pyhealth.models.fedweight.weighted_bce
