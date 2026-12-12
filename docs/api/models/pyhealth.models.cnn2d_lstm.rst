pyhealth.models.CNN2DLSTM
=========================

Overview
--------

CNN2DLSTM is a convolutional recurrent neural network for
multichannel EEG classification. It combines a three-stage
2D convolutional encoder with an LSTM to model temporal EEG
features.

The model supports a configurable number of LSTM layers,
including the two-layer baseline and one-layer ablation used
in the seizure-detection reproducibility experiment.

The implementation is based on the CNN2D-LSTM architecture
from:

Lee et al., "Real-Time Seizure Detection Using EEG:
A Comprehensive Comparison of Recent Approaches Under a
Realistic Setting," 2022.

Example
-------

.. code-block:: python

    from pyhealth.models import CNN2DLSTM

    model = CNN2DLSTM(
        dataset=dataset,
        hidden_dim=512,
        num_layers=2,
        dropout=0.1,
    )

A one-layer LSTM ablation can be created by changing
``num_layers`` to ``1`` while keeping the remaining
configuration fixed.

API Reference
-------------

.. autoclass:: pyhealth.models.CNN2DLSTM
   :members:
   :undoc-members:
   :show-inheritance:
