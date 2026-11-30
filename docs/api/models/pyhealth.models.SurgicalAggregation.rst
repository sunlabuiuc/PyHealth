pyhealth.models.SurgicalAggregation
===================================

Surgical aggregation for class-heterogeneous federated learning (Kulkarni et al.,
ML4H 2024). Each client annotates only a subset of the classes. Clients compute
their loss over the classes they own, the backbone is averaged over all clients,
and each class's classifier-head weight row and bias are averaged only over the
clients that own that class.

:class:`~pyhealth.models.SurgicalAggregationModel` is a DenseNet121
:class:`~pyhealth.models.TorchvisionModel` with that per-client loss and ImageNet
normalization. The federated training loop is not part of the model. See
``examples/cxr/chestxray14_multilabel_surgical.py`` for a loop on NIH ChestX-ray14.

The vanilla and partial-loss federated baselines of the paper use the same model
and functions with ``loss_mode="vanilla"`` or ``"masked"`` and
``method="vanilla"`` or ``"partial_loss"``, which average the whole head.

.. autoclass:: pyhealth.models.SurgicalAggregationModel
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.models.surgical_aggregation.build_owned_mask

.. autofunction:: pyhealth.models.surgical_aggregation.surgical_aggregate

.. autofunction:: pyhealth.models.surgical_aggregation.average_heads

.. autofunction:: pyhealth.models.surgical_aggregation.average_state_dicts

.. autofunction:: pyhealth.models.surgical_aggregation.aggregate_state_dicts

.. autofunction:: pyhealth.models.surgical_aggregation.masked_bce_with_logits
