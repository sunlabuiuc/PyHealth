pyhealth.tasks.next_visit_diagnosis_prediction
===============================================

Next-visit diagnosis prediction: from the ICD-9 diagnosis codes of a
patient's past admissions, predict the codes of the next admission
(multi-label). One sample per patient by default, with the last admission as
the label, as in the SHy paper (https://arxiv.org/abs/2502.10689). Options
cover history length (``max_visits``), 3-digit codes, one sample per
admission (``sample_mode="all_prefixes"``) and visit time gaps.

The heart failure tasks have the same options and predict one yes/no answer: is
heart failure recorded at the next admission? See `Next-visit heart failure`_
below.

.. autoclass:: pyhealth.tasks.next_visit_diagnosis_prediction.NextVisitDiagnosisPredictionMIMIC3
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.tasks.next_visit_diagnosis_prediction.NextVisitDiagnosisPredictionMIMIC4
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.tasks.next_visit_diagnosis_prediction.truncate_icd9

Next-visit heart failure
------------------------

The heart failure task of the Chet paper (Lu et al., `AAAI 2022
<https://arxiv.org/abs/2112.05195>`_), made for
:class:`~pyhealth.models.CHET` but usable with any model that reads nested code
sequences. ``examples/diagnosis_prediction/chet_mimic3.py`` trains CHET on it.

**Label.** ``heart_failure`` is 1 if the admission to predict has an ICD-9 code
starting with ``428`` or, in MIMIC-IV, an ICD-10 code starting with ``I50``.
Heart failure recorded only under another category does not count: hypertensive
(ICD-9 ``402.x1``, ``404.x1`` and ``404.x3``; ICD-10 ``I11.0``, ``I13.0`` and
``I13.2``), rheumatic (``398.91``, ``I09.81``) or after a procedure
(``I97.13-``). ICD-10-CM asks coders to add an ``I50`` code to all of its codes
listed here, and that code does count.

**ICD-10 codes (MIMIC-IV).** Input codes are mapped to ICD-9 with
:class:`~pyhealth.medcode.CrossMap`. Its table lacks many newer ICD-10 codes,
which are left out of the input: ``I48.2`` (atrial fibrillation) becomes
``427.31``, but the newer ``I48.21`` is lost. An earlier admission without any
mapped code is left out too, but such an admission can still be the one to
predict. One diagnosis can also get two input codes: ``I50.9`` becomes
``428.9``, while ICD-9 records often say ``428.0``. ``code_level="3digit"``
merges them.

.. note::

   Differences from the paper and the `authors' code
   <https://github.com/luchang-cs/chet>`_:

   - The authors keep only MIMIC-IV admissions after 2012, sample 10,000
     MIMIC-IV patients and use fixed split sizes. The task does none of this.
   - The authors map ICD-10 with their own table and label from the mapped
     codes. Here ``I50`` codes missing from the mapping also count.
   - The authors drop a patient if any admission has no ICD-9 code after the
     mapping. Here the patient is kept, and an admission counts as a visit if it
     has any diagnosis code.

.. autoclass:: pyhealth.tasks.next_visit_diagnosis_prediction.NextVisitHeartFailurePredictionMIMIC3
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.tasks.next_visit_diagnosis_prediction.NextVisitHeartFailurePredictionMIMIC4
    :members:
    :undoc-members:
    :show-inheritance:
