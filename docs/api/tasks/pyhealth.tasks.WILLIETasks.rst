pyhealth.tasks.WILLIETasks
==========================

Tasks for :class:`~pyhealth.datasets.WILLIEDataset`.
``WILLIEClassification`` builds five-class wound classification samples from
the AZH and Medetec images; ``WILLIESegmentation`` builds image and binary mask
pairs from the FUSeg images. Both select rows either by benchmark split
(``split="train"``, ``"val"`` or ``"test"``) or by the published
cross-validation fold (``fold`` and ``fold_role``). Images are loaded by
:class:`~pyhealth.processors.WoundImageProcessor` and masks by
:class:`~pyhealth.processors.WoundMaskProcessor`.

.. autoclass:: pyhealth.tasks.WILLIEClassification
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.tasks.WILLIESegmentation
    :members:
    :undoc-members:
    :show-inheritance:
