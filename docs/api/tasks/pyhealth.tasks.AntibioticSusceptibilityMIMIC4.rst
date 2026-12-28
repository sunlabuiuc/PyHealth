Antibiotic susceptibility (MIMIC-IV)
====================================

Use a single target for model comparisons. With ``antibiotic=None`` the task
emits a row per eligible specimen and antibiotic, not a pooled label.
See the :doc:`RQ7 runner <../benchmarks/pyhealth.benchmarks.antibiotic_susceptibility>`.

.. autoclass:: pyhealth.tasks.antibiotic_susceptibility_mimic4.AntibioticSusceptibilityMIMIC4
    :members:

.. autofunction:: pyhealth.tasks.antibiotic_susceptibility_mimic4.make_antibiotic_tasks
