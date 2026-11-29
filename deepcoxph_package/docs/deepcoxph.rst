DeepCoxPH
=========

The model maps a dense feature tensor of shape (N, D) to N log-risk scores.
Train using the negative Cox partial log-likelihood with Breslow tie handling.
Event indicators are 1 for observed events and 0 for right censoring. Use
full risk sets rather than arbitrary minibatches. Fit the baseline cumulative
hazard on training data after training. Survival predictions are evaluated
as a right-continuous step function and have shape (N, number of horizons).

API
---

* ``DeepCoxPH(in_features, hidden_layers=(100,), dropout=0.1)``
* ``cox_partial_llk_loss(log_risk, times, events)``
* ``fit_breslow_hazard(model, X_train, times_train, events_train)``
* ``predict_survival(model, X_test, eval_times, base_times, base_cumhaz)``

See the README for reproduction commands and limitations. This documentation
is for the standalone implementation, not a registered PyHealth model.
