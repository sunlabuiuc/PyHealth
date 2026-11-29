pyhealth.metrics.survival
=========================

Metrics for right-censored survival predictions: Harrell's concordance index,
the IPCW Brier score (Graf et al., 1999) and the cumulative/dynamic AUC
(Uno et al., 2007). Censoring weights come from the Kaplan-Meier estimate of
the censoring distribution on the evaluated data.

.. code-block:: python

    from pyhealth.metrics import survival_metrics_fn

    scores = survival_metrics_fn(
        duration, event, risk, survival=surv_curves, time_grid=grid, times=[7, 30]
    )
    # {'c_index': ..., 'auc@7': ..., 'brier@7': ..., 'auc@30': ..., 'brier@30': ...}

.. currentmodule:: pyhealth.metrics.survival

.. autofunction:: concordance_index

.. autofunction:: ipcw_brier_score

.. autofunction:: cumulative_dynamic_auc

.. autofunction:: survival_metrics_fn

Group fairness
--------------

From `Hu and Chen (2022) <https://arxiv.org/abs/2211.10508>`_; 0 is fairest.

.. autofunction:: concordance_imparity

.. autofunction:: group_fairness
.. autofunction:: individual_fairness

.. autofunction:: intersectional_fairness

Cox model evaluation
--------------------

Every metric reported by `Hu and Chen (2022)
<https://arxiv.org/abs/2211.10508>`_.

.. autofunction:: cox_evaluation_fn

.. autofunction:: breslow_survival

.. autofunction:: log_partial_likelihood

.. autofunction:: integrated_ipcw_brier_score

.. autofunction:: mean_cumulative_dynamic_auc
