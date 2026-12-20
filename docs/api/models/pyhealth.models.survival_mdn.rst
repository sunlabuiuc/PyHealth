pyhealth.models.SurvivalMDN
===========================

Overview
--------

Survival MDN predicts a covariate-dependent Gaussian mixture in latent time and
maps it to positive event time. The right-censored likelihood combines observed
event densities with survival probabilities for censored records. Event terms
include the inverse-transform Jacobian. The default softplus mapping follows
Han, Goldstein and Ranganath, `Survival Mixture Density Networks
<https://proceedings.mlr.press/v182/han22a.html>`_ (MLHC 2022).
The exponential mapping supports a controlled ablation.

The default ``weight_mode="patient"`` predicts mixture weights from features.
``weight_mode="shared"`` learns one cohort-wide weight vector, and
``weight_mode="uniform"`` holds all weights equal. All three modes predict
component means and scales from patient features.

Component families
------------------

Components are Gaussian by default. ``component_types`` selects the family of
each component, for example ``component_types=["gaussian", "logistic",
"gaussian"]`` for a heterogeneous mixture or ``["logistic"] * num_components``
for an all-logistic one. The logistic component is the generalized logistic of
Appendix C of the paper: its survival function is
``S(z) = sigmoid(-z) ** alpha`` with ``z = (y - mu) / sigma``, so its log-density
falls off like ``|y|`` in the tails instead of ``y**2``, and ``alpha > 0`` adds
skewness. Logistic components add one output head for ``alpha`` (the forward
pass then also returns ``mixture_alphas``); with the default ``None`` there is
no extra parameter and the model is unchanged. ``alpha`` outputs that belong to
Gaussian components are unused. Likelihoods are evaluated in log space, and the
time transformation and Jacobian are shared by all component families.

``examples/survival_mdn_component_types.py`` trains the three variants on
synthetic data::

    python examples/survival_mdn_component_types.py --epochs 30

Inputs and outputs
------------------

Create a PyHealth sample dataset with ``features: tensor`` as input schema and
``duration: tensor, event: tensor`` as output schema. Each sample contains a
dense feature vector, one strictly positive duration and one event indicator
(one for observed event, zero for censoring). Durations and evaluation grids
must use the same units; the SUPPORT example uses years plus 0.001 years.

``SurvivalMDN(dataset, hidden_dim=32, num_components=10)`` returns mean censored
NLL in ``loss``, labels in ``y_true`` with columns duration and event, and survival
curves in ``y_prob`` with shape ``[batch, len(time_grid)]``. ``logit`` concatenates
raw weight logits, means and raw scale logits; it is not a classification score.
Mixture parameters are also returned. Supply a time grid appropriate to your
dataset rather than assuming the default SUPPORT-oriented grid is universal.

``predict_survival`` temporarily uses evaluation mode and disables gradients.
It restores each module's previous training/evaluation mode, even on error.
BatchNorm requires at least two samples per training minibatch. ``mode=None`` is intentional: use the custom
survival loop and metrics, not PyHealth's classification metric dispatcher.

Example and ablation
--------------------

From a PyHealth checkout with this contribution installed::

    python examples/support_survival_survival_mdn.py --epochs 2 --vary-hidden

This uses synthetic data. For the existing dataset route, pass
``--source support2 --data /path/support2.csv``. An explicit ``sno`` or
``patient_id`` column is required. The benchmark route uses the verified encoded
table and exact membership CSV. Both routes fit scaling on training data only.

The example compares softplus and exponential mappings under paired settings;
``--vary-hidden`` additionally compares widths 32 and 64. Setup, historical
results, limitations and complete commands are in
``examples/survival_mdn_results/README.md``. The historical experiments used the
standalone core; companion validation documents native PyHealth checks.

The mixture-weight comparison is described in
``examples/survival_mdn_weight_ablation.md``. To check it with synthetic data::

    python examples/support_time_to_event_survival_mdn.py --synthetic --epochs 2 --seeds 0 --hidden-sizes 32 --output-dir output/weight-smoke

API
---

.. autoclass:: pyhealth.models.SurvivalMDN
   :members:
   :show-inheritance:
