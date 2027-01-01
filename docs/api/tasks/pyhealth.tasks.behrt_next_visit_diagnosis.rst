pyhealth.tasks.behrt_next_visit_diagnosis
=========================================

Next-visit diagnosis prediction in the input format of BEHRT (Li et al.,
`Scientific Reports 2020 <https://www.nature.com/articles/s41598-020-62922-y>`_):
one token sequence per patient, ``[CLS]`` then each visit's codes followed by
``[SEP]``, with the patient's age at each token's visit and a visit segment that
alternates between 0 and 1. The cohort, codes and label are those of the
:doc:`next-visit diagnosis tasks <pyhealth.tasks.next_visit_diagnosis_prediction>`.
Pass the ``age`` and ``segment`` features to :class:`~pyhealth.models.BEHRT`.
``examples/diagnosis_prediction/behrt_mimic3.py`` trains BEHRT on them.

.. autoclass:: pyhealth.tasks.behrt_next_visit_diagnosis.BEHRTNextVisitDiagnosisMIMIC3
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.tasks.behrt_next_visit_diagnosis.BEHRTNextVisitDiagnosisMIMIC4
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.tasks.behrt_next_visit_diagnosis.behrt_tokens
