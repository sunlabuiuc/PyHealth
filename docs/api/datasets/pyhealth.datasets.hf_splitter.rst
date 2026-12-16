pyhealth.datasets.hf_splitter
===================================

Stratified splitting functions for Hugging Face ``datasets`` objects, returned as ``datasets.DatasetDict`` splits.

``split_by_label`` stratifies a single-label column; ``split_by_multilabel`` stratifies rows whose label column holds a list of labels per row, with optional rebalancing of labels missing from a preferred split. Both accept split names through the ``ratios`` mapping keys and validate ratios with the same rules as :doc:`pyhealth.datasets.splitter`.

.. automodule:: pyhealth.datasets.hf_splitter
    :members:
    :undoc-members:
    :show-inheritance:
