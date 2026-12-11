DeepCoxPH
=========

.. automodule:: pyhealth.models.deepcoxph
    :members:
    :show-inheritance:

.. math::

    \ell(\theta) = -\frac{1}{\sum_{i=1}^{N} \delta_i}
    \sum_{i : \delta_i = 1}
    \left(
        h_\theta(x_i) - \log \sum_{j \in \mathcal{R}(T_i)} \exp\bigl(h_\theta(x_j)\bigr)
    \right),
    \qquad
    \hat{S}(t \mid x_i) = \exp\bigl(-\hat{H}_0(t)\exp(h_\theta(x_i))\bigr)

Notes
-----

``DeepCoxPH`` parameterizes the log-hazard ratio :math:`h_\theta(x)` of a Cox
proportional hazards model using a multilayer perceptron without a final bias
term. Tied event times are handled via the Breslow approximation, and individual
survival probabilities are evaluated as a right-continuous step function using
the Breslow baseline cumulative hazard :math:`\hat{H}_0(t)` estimated on
training data after training.

Usage
-----

Train with ``Trainer`` using full-batch dataloaders so exact risk sets are
preserved during partial log-likelihood computation. The model opts out of
classification label processors and optimizes the Cox partial log-likelihood
directly. After training, call ``model.fit_baseline_hazard(train_loader)`` and
``model.predict_survival(features, eval_times)`` to obtain survival curves.

References
----------

Nagpal, C., Potosnak, W., Dubrawski, A. "auton-survival: an Open-Source
Package for Regression, Counterfactual Estimation, Evaluation and Phenotyping
with Censored Time-to-Event Data." MLHC 2022 (PMLR 182), 585-608.
https://arxiv.org/abs/2204.07276

See ``examples/support2_deepcoxph.py`` for a complete SUPPORT2 survival
modeling example.