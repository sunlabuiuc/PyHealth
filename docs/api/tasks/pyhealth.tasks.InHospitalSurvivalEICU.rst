pyhealth.tasks.InHospitalSurvivalEICU
=====================================

Time to in-hospital death from the first 36 hours after hospital admission on
eICU-CRD, one of the two datasets of TrajSurv (Zeng et al., `TrajSurv: Learning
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
- 46 of the paper's 51 hourly variables: PyHealth's eICU config does not load
  central venous pressure, the three pulmonary artery pressures and end-tidal
  CO2. The threshold of 20 is unchanged, so slightly fewer hours pass it.
- Sex is a static variable; the paper's eICU list has only age and body mass
  index.
- Demographics come from the first ICU stay, not the mean over ICU stays.

API Reference
-------------

.. autoclass:: pyhealth.tasks.InHospitalSurvivalEICU
    :members:
    :undoc-members:
    :show-inheritance:
