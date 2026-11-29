pyhealth.models.DRLCox
======================

DRL-Cox implements the Wasserstein distributionally robust formulation of
Jin, Wise, and Paschalidis (CHIL 2025). Install ``pyhealth[drlcox]`` to fit
the model with an exponential-cone solver.

Unlike gradient-based models, DRL-Cox requires the full training risk sets.
Use ``model.fit(train_data)`` rather than ``Trainer.train``. Its predictions
are log-relative-hazard scores; use censor-aware survival metrics rather than
classification metrics. The additional ``duration`` and ``event`` fields
remain separate labels in the sample dataset.

.. autoclass:: pyhealth.models.DRLCox
    :members:
    :undoc-members:
    :show-inheritance:

See the `paper <https://arxiv.org/abs/2506.01348>`_ and
``examples/whas500_survival_drlcox.py`` for the complete WHAS500 reproduction
and constraint-window ablation.
