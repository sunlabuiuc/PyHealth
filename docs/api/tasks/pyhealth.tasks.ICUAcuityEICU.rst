pyhealth.tasks.ICUAcuityEICU
============================

Real-time ICU acuity on eICU-CRD, the setting of APRICOT-M (Contreras et al.,
Nature Communications 2025): every 4 hours, the events of the past 4 hours
predict the next 4 hours' acuity state (discharge, stable, unstable,
deceased), stable/unstable transitions and the stop or onset of mechanical
ventilation, vasopressors and CRRT. Same fields and labels as
:class:`~pyhealth.tasks.ICUAcuityMIMIC4`, so a
:class:`~pyhealth.models.APRICOTM` runs on either.

``examples/apricotm_eicu_acuity.py`` trains APRICOT-M on the task, with a
patient split or the paper's split by hospital.

.. autoclass:: pyhealth.tasks.ICUAcuityEICU
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.tasks.acuity_eicu.therapy_periods
