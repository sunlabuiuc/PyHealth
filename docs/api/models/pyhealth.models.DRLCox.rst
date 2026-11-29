pyhealth.models.DRLCox
======================

DRL-Cox implements the Wasserstein distributionally robust formulation of
Jin, Wise, and Paschalidis (CHIL 2025). Fitting requires the optional CVXPY
package and an exponential-cone solver (CLARABEL by default). Install them
separately:

.. code-block:: bash

    python -m pip install cvxpy clarabel

For the full WHAS500 example, also install the optional baseline, dataset,
metric and plotting packages:

.. code-block:: bash

    python -m pip install lifelines scikit-survival matplotlib

CVXPY is loaded only when fitting. The model can be imported and a fitted
checkpoint can be used for prediction without these optional packages.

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
