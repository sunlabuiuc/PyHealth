pyhealth.tasks.PTBXLBinaryClassification
========================================

Binary detection of one diagnostic superclass (MI, HYP, STTC, CD or NORM) on
PTB-XL 12-lead ECGs, resampled to 250 Hz as in
`Raghu et al., CHIL 2022 <https://proceedings.mlr.press/v174/raghu22a.html>`_.

The default output (250 Hz, 2496 samples) is decimated from the 500 Hz records,
so build the dataset with ``PTBXLDataset(root, sampling_rate=500)``. The task
raises a ``ValueError`` when its rate does not divide the dataset's.

.. autoclass:: pyhealth.tasks.PTBXLBinaryClassification
    :members:
    :undoc-members:
    :show-inheritance:
