pyhealth.tasks.physionet2012_stepwise_mortality
===============================================

Mortality inputs for the step-wise embedding model of Kuznetsova et al., "On
the Importance of Step-wise Embeddings for Heterogeneous Clinical
Time-Series", ML4H 2023,
https://proceedings.mlr.press/v225/kuznetsova23a.html, on PhysioNet 2012. The
first 48 hours of each ICU stay become

* an hourly grid of the 36 series of ``MORTALITY_VARIABLES`` (defined in
  ``pyhealth.tasks.physionet2012_inhospital_mortality``; hourly means, 0 where
  unobserved),
* an ``observed`` mask of the same shape,
* eight static features (age, gender, ICU type, height),

and the label is in-hospital death. There is no lab-event stream and no
padding mask: the step-wise model reads the dense hourly grid only.

Use it with :class:`~pyhealth.datasets.PhysioNet2012Dataset`. Normalize with
:func:`~pyhealth.tasks.physionet2012_normalization` over the training records
only, as for :class:`~pyhealth.tasks.PhysioNet2012InHospitalMortality`.

Negative values
---------------

Set A has 24 negative ``Temp`` rows (23 at -17.8, one at -12.5; likely unit or
entry errors). A negative value entering an hourly mean would corrupt it, so
the task drops every negative observation before the grid is built, and a stay
with no non-negative observation yields no sample. The normalization is the
upstream path, which reads the unfiltered events: the 15 training-split rows of
the 24 still enter the training medians and percentiles, where their effect is
negligible.

Organ groups
------------

:data:`~pyhealth.tasks.physionet2012_stepwise_mortality.ORGAN_GROUPS` partitions the 36 series into eight organ systems, one
embedding step each, and :func:`~pyhealth.tasks.group_indices` maps them to grid columns. The
authors do not publish their ``feature_meta.json``, so the assignments are
judgement calls where a series fits more than one system:

=====================================  =========================================
Group                                  Series (judgement call)
=====================================  =========================================
``nervous``                            ``GCS``
``circulatory``                        ``HR``, ``SysABP``, ``MAP``, ``DiasABP``,
                                       ``NISysABP``, ``NIMAP``, ``NIDiasABP``;
                                       ``Lactate`` and the troponins
                                       (perfusion and cardiac injury)
``hematologic``                        ``HCT``, ``Platelets``
``immune``                             ``WBC``
``liver``                              ``ALP``, ``ALT``, ``AST``,
                                       ``Albumin`` (synthesis),
                                       ``Bilirubin`` (clearance)
``pulmonary``                          ``RespRate``, ``FiO2``, ``SaO2``,
                                       ``PaO2``, ``PaCO2``, ``pH`` (blood gases
                                       and ventilation)
``renal``                              ``Creatinine``, ``BUN``, ``Urine``, and
                                       the electrolytes ``Na``, ``K``, ``Mg``,
                                       ``HCO3`` (one clinical renal panel)
``other``                              ``Weight``, ``Glucose``, ``Temp``,
                                       ``Cholesterol`` (general state, not an
                                       organ panel)
=====================================  =========================================

``MechVent`` has no group: the upstream series already leave the ventilation
flag out.

.. autoclass:: pyhealth.tasks.StepWiseMortality
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.tasks.group_indices

.. autodata:: pyhealth.tasks.physionet2012_stepwise_mortality.ORGAN_GROUPS
    :no-value:
