pyhealth.models.DeepCoxMixtures
===============================

Overview
--------

Deep Cox Mixtures estimates survival probabilities for right-censored
time-to-event data. A shared encoder predicts patient-specific mixture weights
and log hazard ratios. Each component has a baseline survival curve fitted
with a Breslow estimator and interpolated with a spline.

The model follows Nagpal et al., `Deep Cox Mixtures for Survival Regression
<https://proceedings.mlr.press/v149/nagpal21a.html>`_ (MLHC 2021).

Inputs and outputs
------------------

Use a PyHealth sample dataset with a dense numeric vector in the ``features``
input field and scalar tensors in the ``duration`` and ``event`` output fields.
Durations must be strictly positive. Set the event indicator to one for an
observed event and zero for right censoring. Set ``time_grid`` in the same
units as the durations.

Once baselines are fitted, ``forward`` returns the Q-loss in ``loss``,
duration and event labels in ``y_true``, and survival probabilities in
``y_prob`` with shape ``[batch, len(time_grid)]``. It also returns the
component log hazard ratios and log mixture weights. Use ``predict_survival``
to obtain survival probabilities at specified times from feature tensors.

Training uses the expectation-maximization loop in the example script. The
loop fits baseline survival curves using the training data. Keep the fitted
splines alongside model weights when saving a checkpoint, then restore them
with ``set_baselines`` before prediction.

Example and ablation
--------------------

From the root of this PyHealth checkout, install the survival dependencies
and run a short synthetic example::

    python -m pip install -e '.[survival]'
    python examples/support2_survival_time_to_event_deep_cox_mixtures.py \
        --synthetic --epochs 2

To compare three mixture components with the single-Cox control on SUPPORT2,
run both configurations with the same seed and save separate results::

    python examples/support2_survival_time_to_event_deep_cox_mixtures.py \
        --k 3 --seed 42 --output support2_dcm_k3.json
    python examples/support2_survival_time_to_event_deep_cox_mixtures.py \
        --k 1 --seed 42 --output support2_dcm_k1.json
    python examples/support2_survival_time_to_event_deep_cox_mixtures.py \
        --folds 5 --k 3 --seed 42 --output support2_dcm_k3.json
    python examples/support2_survival_time_to_event_deep_cox_mixtures.py \
        --folds 5 --k 1 --seed 42 --output support2_dcm_k1.json    

The script downloads SUPPORT2 as needed and fits feature scaling on the
training split. Its docstring records the 5-fold comparison. Time-dependent
concordance was 0.6296 for three components and 0.6125 for the single-Cox
control, and the mixture had lower ECE at all three event-time percentiles.

API
---

.. autoclass:: pyhealth.models.DeepCoxMixtures
   :members:
   :show-inheritance:
