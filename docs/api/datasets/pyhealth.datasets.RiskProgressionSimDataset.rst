pyhealth.datasets.RiskProgressionSimDataset
===========================================

Simulated patient trajectories with a known latent state at every visit.
Nothing needs to be downloaded: the first time the dataset is pointed at an
empty folder it simulates the cohort and writes the two tables it needs there.

It is the synthetic benchmark of Noroozizadeh, Weiss and Chen (2023),
`Temporal Supervised Contrastive Learning for Modeling Patient Risk
Progression <https://proceedings.mlr.press/v225/noroozizadeh23a.html>`_
(ML4H 2023, Section 4.1 and Appendix A.4.3). The authors' code is at
`Shahriarnz14/Temporal-Supervised-Contrastive-Learning
<https://github.com/Shahriarnz14/Temporal-Supervised-Contrastive-Learning>`_.
Our code is written independently and follows their recipe.

Each patient has three visits and a binary outcome that belongs to the whole
trajectory. A visit is a noisy point on the unit circle. There are four
possible trajectories and ten latent states:

- outcome 1: 0 -> 45 -> 80 degrees, and 180 -> 135 -> 100 degrees
- outcome 0: 0 -> -45 -> -80 degrees, and 180 -> -135 -> -100 degrees

The two outcomes start from the same two states, so the first visit carries no
information about the outcome, and patients with the same outcome can be in
clearly different states. Because the states are known, an embedding can be
scored against them, for example with the silhouette index or with the
accuracy of a classifier that predicts the state from the embedding.

The paper gives the angle noise as N(0, 8) and does not say whether the 8 is a
variance or a standard deviation. As a variance, the usual notation, it is a
standard deviation of 2.83 degrees. The authors' code and released data file
use 0.05 radians (2.86 degrees), which agrees with that reading and is the
default of ``RiskProgressionSimConfig.noise_std_deg``. Read as a standard
deviation, the noise is 8 degrees (``HIGH_NOISE_STD_DEG``). That is a harder
variant: the final states at 80 and 100 degrees overlap, and the paper's
silhouette index of 0.98 cannot be reached. The released data file also places
the later states at 40/140 and 75/105 degrees instead of the 45/135 and 80/100
degrees of the text; this dataset follows the text.

Two further settings are our extensions, used for ablations:

- ``n_nuisance`` adds features that are pure noise.
- ``missing_rate`` removes feature values at random.

The default task is :class:`pyhealth.tasks.RiskProgressionPrediction`. See
``examples/risk_progression_sim_risk_progression_prediction_temporalscl.py``
for the full pipeline with :class:`pyhealth.models.TemporalSCL` and supervised
baselines, and for the ablation study.

``examples/synthetic_risk_progression_temporalscl.py`` runs the same experiment
on data it generates itself, without this dataset. The docstring of the example
above says how the two scripts relate and compares their numbers.

.. autoclass:: pyhealth.datasets.RiskProgressionSimDataset
    :members:
    :undoc-members:
    :show-inheritance:

Simulator
---------

``simulate_risk_progression`` needs only numpy. It returns the arrays without
writing files or building a dataset.

.. autoclass:: pyhealth.datasets.risk_progression_sim.RiskProgressionSimConfig
    :members:
    :undoc-members:

.. autofunction:: pyhealth.datasets.risk_progression_sim.simulate_risk_progression
