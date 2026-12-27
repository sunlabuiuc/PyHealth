pyhealth.tasks.InHospitalSurvivalMIMIC3
=======================================

Time to in-hospital death from the first 36 hours after hospital admission on
MIMIC-III, one of the two datasets of TrajSurv (Zeng et al., `TrajSurv: Learning
Continuous Latent Trajectories from Electronic Health Records for Trustworthy
Survival Prediction <https://arxiv.org/abs/2508.00657>`_, MLHC 2025). Pairs with
:class:`~pyhealth.models.TrajSurv` (the ``dynamic`` series) and
:class:`~pyhealth.models.SurvivalMDN` (the flat ``summary`` vector).
``examples/trajsurv_mimic3_eicu_survival.py`` trains both.

Differences from the paper
--------------------------

- Values outside a plausible range are dropped (YAIB's ranges where YAIB has
  the variable). The authors apply no such filter.
- An hour counts as observed with more than 20 variables, as the paper says.
  The authors' eICU code instead asks for at least 20 filled columns, counting
  the ID, time and outcome columns.
- Records cover ``[hour, hour + 1)``, and ``duration`` starts at the end of the
  last one.
- Temperature charted in Fahrenheit (item 223761) is converted and used too. The
  authors read only the Celsius item.
- Body mass index uses the height and admission weight charted in the window.
  The authors' code for it is not published.

API Reference
-------------

.. autoclass:: pyhealth.tasks.InHospitalSurvivalMIMIC3
    :members:
    :undoc-members:
    :show-inheritance:
