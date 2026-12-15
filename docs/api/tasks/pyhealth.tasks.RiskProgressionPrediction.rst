pyhealth.tasks.RiskProgressionPrediction
========================================

Predict a patient's outcome from the visits observed so far, to study how the
predicted risk changes as more visits come in. Works with
:class:`pyhealth.datasets.RiskProgressionSimDataset` and follows the setup of
Noroozizadeh, Weiss and Chen (2023), `Temporal Supervised Contrastive Learning
for Modeling Patient Risk Progression
<https://proceedings.mlr.press/v225/noroozizadeh23a.html>`_ (ML4H 2023).

The task has six options:

- ``sample_level``: one sample per patient (``"trajectory"``) or one per visit
  (``"snapshot"``, the paper's evaluation protocol).
- ``observed_steps``: the prediction window, i.e. how many of the first visits
  are observed.
- ``label``: the binary ``"outcome"``, or the true latent ``"state"`` of the
  last observed visit (ten classes).
- ``missing_indicators``: whether to append recorded/filled-in indicators.
- ``fill_values``: what a missing value gets when the feature was never
  recorded before. A missing value first takes the patient's last recorded
  value. Without one it takes 0 by default. The paper uses a population median
  there: pass ``fill_values=dataset.feature_medians(train_patient_ids)``.
- ``time_inputs``: whether ``times`` and ``length`` are model inputs, see
  below.

With the default ``time_inputs=True`` the samples carry ``trajectory``,
``times`` and ``length``. :class:`pyhealth.models.TemporalSCL` reads the last
two only when it is given their names. Without ``time_key`` it assumes one unit
of time between visits, and without ``length_key`` that no trajectory is
padded:

.. code-block:: python

    samples = dataset.set_task(RiskProgressionPrediction())
    model = TemporalSCL(
        samples, "trajectory", time_key="times", length_key="length"
    )

Models that treat every input field as a feature (``RNN``, ``Transformer``,
``RETAIN``, ``LogisticRegression``) need ``time_inputs=False``.

.. autoclass:: pyhealth.tasks.RiskProgressionPrediction
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.tasks.risk_progression_prediction.impute_trajectory
