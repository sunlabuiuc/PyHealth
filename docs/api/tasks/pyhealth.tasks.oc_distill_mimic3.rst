pyhealth.tasks.oc_distill_mimic3
================================

ICU risk prediction tasks of OC-Distill (Liang et al., MLHC 2026,
https://arxiv.org/abs/2604.16878) on :class:`~pyhealth.datasets.MIMIC3Dataset`:
in-hospital mortality and remaining ICU length of stay (10 classes) from the
first 48, 72 or 96 hours of an ICU stay. Each sample holds the hourly series
of 12 vital signs and their masks (MIMIC-III benchmark variables, cleaning
and imputation), the clinical notes of the window (or a structured
pseudo-note built from admission data, drugs and abnormal labs when there are
none, as in reduced-scale data), and the admission's ICD-9 codes for
ontology-aware contrastive pretraining.

.. code-block:: python

    from pyhealth.datasets import MIMIC3Dataset
    from pyhealth.tasks import OCDistillMortalityMIMIC3

    dataset = MIMIC3Dataset(
        root="/path/to/mimic-iii",
        tables=["chartevents", "labevents", "diagnoses_icd", "noteevents",
                "prescriptions"],
    )
    samples = dataset.set_task(OCDistillMortalityMIMIC3(observation_hours=48))

.. autoclass:: pyhealth.tasks.OCDistillMortalityMIMIC3
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.tasks.OCDistillLengthOfStayMIMIC3
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.tasks.oc_distill_mimic3.los_to_bin

.. autofunction:: pyhealth.tasks.oc_distill_mimic3.clean_note_text
