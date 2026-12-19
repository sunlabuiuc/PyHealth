pyhealth.models.MixLSTM
===================================

Relaxed parameter sharing for clinical time series, from
`Oh et al., "Relaxed Parameter Sharing: Effectively Modeling Time-Varying
Relationships in Clinical Time-Series", MLHC 2019
<https://proceedings.mlr.press/v106/oh19a.html>`_.

A standard LSTM applies the same weights at every time step. mixLSTM keeps
``K`` independent copies of the recurrent weights and, at each step, applies a
learned convex combination of them, so the model can change its rules over the
course of a hospital stay. ``num_mixtures=1`` is a plain LSTM and
``mixing="hard"`` is the paper's shiftLSTM baseline. The module provides
``MixLSTMLayer``, the recurrent layer on its own, and ``MixLSTM``, the
complete model, which is a drop-in alternative to :doc:`pyhealth.models.RNN`
for sequence and time-series inputs.

.. autoclass:: pyhealth.models.MixLSTMLayer
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.MixLSTM
    :members:
    :undoc-members:
    :show-inheritance:
