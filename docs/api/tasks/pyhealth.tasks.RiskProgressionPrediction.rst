pyhealth.tasks.RiskProgressionPrediction
========================================

Predict a patient's outcome from the visits observed so far, to study how the
predicted risk changes as more visits come in. Works with
:class:`pyhealth.datasets.RiskProgressionSimDataset` and follows the setup of
Noroozizadeh, Weiss and Chen (2023), `Temporal Supervised Contrastive Learning
for Modeling Patient Risk Progression
<https://proceedings.mlr.press/v225/noroozizadeh23a.html>`_ (ML4H 2023).

The task has four options:

- ``sample_level``: one sample per patient (``"trajectory"``) or one per visit
  (``"snapshot"``, the paper's evaluation protocol).
- ``observed_steps``: the prediction window, i.e. how many of the first visits
  are observed.
- ``label``: the binary ``"outcome"``, or the true latent ``"state"`` of the
  last observed visit (ten classes).
- ``missing_indicators``: whether to append recorded/filled-in indicators.
  Missing values are filled as in the paper's clinical data: last recorded
  value first, a population value otherwise.

With the default ``time_inputs=True`` the samples carry ``trajectory``,
``times`` and ``length``, which is what :class:`pyhealth.models.TemporalSCL`
reads. Models that treat every input field as a feature (``RNN``,
``Transformer``, ``RETAIN``, ``LogisticRegression``) need
``time_inputs=False``.

.. autoclass:: pyhealth.tasks.RiskProgressionPrediction
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.tasks.risk_progression_prediction.impute_trajectory
