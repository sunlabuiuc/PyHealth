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

Two things to know before swapping it in for ``RNN``:

* ``MixLSTM`` is one recurrent layer in one direction, so ``num_layers`` and
  ``bidirectional`` are not accepted (they raise a ``ValueError``);
  ``rnn_type`` works as an alias of ``cell``.
* With ``mixing="time"``, ``time_kind`` must say what each feature's time
  stamps hold. ``StageNetProcessor`` gives gaps since the previous visit
  (``"gap"``, the default); ``StageNetTensorProcessor`` gives the time since
  the start of each admission and needs ``"offset"``, e.g.
  ``time_kind={"icd_codes": "gap", "labs": "offset"}`` for
  ``MortalityPredictionStageNetMIMIC4``. Leaving such a feature on the default
  raises a warning.
* For numeric inputs without a processor mask, padded steps are read off the
  raw values, so an all-zero step counts as padding. Pass a right-padded
  boolean ``<feature_key>_mask`` of shape ``[B, T]`` to ``forward`` to keep
  such steps, as with ``RNN``.

The ablation script ``examples/mimic4_mortality_mixlstm.py`` reports results
on the 100-patient MIMIC-IV demo in
``examples/mimic4_mortality_mixlstm_results.md``; with two or three deaths per
test split, means below 0.5 there are seed noise, not a property of a
configuration.

.. autoclass:: pyhealth.models.MixLSTMLayer
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.MixLSTM
    :members:
    :undoc-members:
    :show-inheritance:
