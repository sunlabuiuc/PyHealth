pyhealth.datasets.MIMIC3ICUDataset
==================================

Overview
--------

MIMIC-III v1.4 ICU stays with charted, laboratory, infusion and procedure
events, for hourly ICU time-series tasks such as the ARF, shock and mortality
tasks of Oh et al. (2019). Unlike :class:`~pyhealth.datasets.MIMIC3Dataset`, it
keeps only the ITEMIDs a task reads while loading each event table (by default
those of :class:`~pyhealth.tasks.ICUOutcomePredictionMIMIC3`), so the 330M-row
CHARTEVENTS table is cached at a fraction of its size. It also loads the ICU
stay fields of the MIMIC-III benchmark cohort (first and last ward and care
unit, length of stay). MIMIC-III is credentialed; the open 100-patient
`MIMIC-III demo <https://physionet.org/content/mimiciii-demo/1.4/>`_ works with
the same class. ``root`` is the folder with ``PATIENTS.csv(.gz)``,
``ICUSTAYS.csv(.gz)``, ``CHARTEVENTS.csv(.gz)``, and so on.

:class:`~pyhealth.datasets.MIMIC3BenchmarkSplit` is the patient split of the
MIMIC-III benchmark (Harutyunyan et al., 2019), which Oh et al. (2019) use; pass
it to ``set_task(task, split=...)``.

Source: `MIMIC-III Clinical Database v1.4 <https://physionet.org/content/mimiciii/1.4/>`_
(Johnson et al., Scientific Data 3, 160035, 2016)

API Reference
-------------

.. autoclass:: pyhealth.datasets.MIMIC3ICUDataset
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.datasets.MIMIC3BenchmarkSplit
    :members:
    :undoc-members:
    :show-inheritance:
