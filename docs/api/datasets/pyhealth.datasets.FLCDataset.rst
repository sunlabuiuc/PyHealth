pyhealth.datasets.FLCDataset
============================

Overview
--------

Serum free light chain (FLC) mortality study of 7,874 residents of Olmsted
County aged 50 or older (Dispenzieri et al., 2012), used by `Hu and Chen
(2022)`_ to study fairness in survival analysis.

The data is public as ``flchain`` in the R ``survival`` package and ships with
scikit-survival as ``flchain.arff``. Convert a local copy with
``prepare_flc_csv``, then point the loader at the output folder. Nothing is
downloaded.

API reference
-------------

.. autoclass:: pyhealth.datasets.FLCDataset
    :members:
    :show-inheritance:

.. autofunction:: pyhealth.datasets.prepare_flc_csv

.. _Hu and Chen (2022): https://arxiv.org/abs/2211.10508
