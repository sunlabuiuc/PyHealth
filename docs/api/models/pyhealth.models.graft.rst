GRAFT: Gated Residual Accelerated Failure Time
============================================

GRAFT separates survival ranking from post-training calibration. Gaussian
stochastic gates select covariates and a residual MLP produces a score that
increases with survival time. Its objective averages soft-Spearman losses over
independently imputed event times for censored training subjects.

Paper: https://arxiv.org/abs/2602.07884

Use ``LocalKMImputer.fit`` on the training fold only. Pass its log-time draws
to the model during training. Inference uses features only and requires
``model.eval()``. Scores are not probabilities. The example optionally fits a
one-dimensional CoxPH calibrator using training scores and outcomes only.

The L2 isotonic rank projection uses native PyTorch autograd and CPU PAVA block
discovery; no compiled ``torchsort`` extension is required. This favors portable
small-minibatch experiments; CPU/GPU synchronization can limit GPU throughput.
The local-KM estimator uses nearest neighbors, excludes self, renormalizes
remaining finite event mass, and records fallback frequency for unsupported
tails (fallback time is 1.1 times the censoring time, as in the authors' code).

Run ``python examples/support2_survival_graft.py --synthetic --epochs 2`` for an
offline example, or supply ``--root /path/to/support2`` for a real-data ablation.
See ``examples/graft_ablation.md`` for setup, measured results and limitations.

.. autoclass:: pyhealth.models.GRAFT
   :members:
   :show-inheritance:

.. autoclass:: pyhealth.models.graft.LocalKMImputer
   :members:
