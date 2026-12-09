pyhealth.models.MixLSTM
=======================

mixLSTM (Oh et al., `Relaxed Parameter Sharing: Effectively Modeling
Time-Varying Relationships in Clinical Time-Series
<https://proceedings.mlr.press/v106/oh19a.html>`_, MLHC 2019) relaxes the
parameter sharing of an LSTM over time: K independent LSTM cells are mixed
with per-step coefficients on the simplex, for every LSTM and output-layer
weight. One implementation covers the LSTM (K = 1), shiftLSTM-K (fixed one-hot
coefficients), mixLSTM-K (learned per-step coefficients) and two extensions
(coefficients from a small network of time, or of the hidden state and time).
The separate callable :class:`~pyhealth.models.MixLSTMLayer`, the mixed output
layer :class:`~pyhealth.models.MixedLinear` and the complete model
:class:`~pyhealth.models.MixLSTM`, which trains with target replication and
scores a sample by its maximum per-step risk.

The module also has the paper's baselines that are not LSTMs with a time
input, trained and scored the same way: :class:`~pyhealth.models.HyperLSTM`
(with its layer :class:`~pyhealth.models.HyperLSTMLayer`; Ha et al., 2017), an
LSTM whose weights a smaller LSTM rescales at every step, and
:class:`~pyhealth.models.HourlyMLP`, the per-hour feed-forward network (NN, or
NN+t with a relative-time input).

API Reference
-------------

.. autoclass:: pyhealth.models.MixLSTMLayer
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.MixedLinear
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.MixLSTM
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.models.mixing_smoothness

.. autoclass:: pyhealth.models.HyperLSTMLayer
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.HyperLSTM
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.HourlyMLP
    :members:
    :undoc-members:
    :show-inheritance:
