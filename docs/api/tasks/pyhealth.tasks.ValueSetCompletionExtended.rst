pyhealth.tasks.ValueSetCompletionExtended
=========================================

Value set completion (RASC) with three options the paper does not test, for ablations: skipping retrieved value sets that share the target's title (leakage control), a neighbor-vote input (the share of retrieved value sets that hold a candidate), and adding candidates whose display names match the target's title (to recover codes retrieval misses). With its defaults it matches :class:`~pyhealth.tasks.ValueSetCompletion`. Works with :class:`~pyhealth.datasets.VSACDataset` and the index from :func:`~pyhealth.tasks.build_retrieval_index`.

.. autofunction:: pyhealth.tasks.value_set_completion_extended.normalize_title

.. autoclass:: pyhealth.tasks.ValueSetCompletionExtended
    :members:
    :undoc-members:
    :show-inheritance:
