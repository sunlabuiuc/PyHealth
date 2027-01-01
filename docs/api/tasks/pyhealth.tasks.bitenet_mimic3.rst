BiteNet on MIMIC-III
====================

Choose the readmission task
---------------------------

.. autoclass:: pyhealth.tasks.bitenet_mimic3.BiteNetOriginalReadmissionMIMIC3

.. autoclass:: pyhealth.tasks.bitenet_mimic3.BiteNetPaperReadmissionMIMIC3

The original task follows the
`released label calculation <https://github.com/Xueping/BiteNet/blob/f9760e58adc3b5c36e934f482a3759533c4c80e9/dataset/dataset_full.py#L99-L106>`_.
The paper task uses admission type as a proxy for the unplanned returns in
`Section V-B <https://arxiv.org/abs/2009.13252>`_. Both include day 30.

Compare matched patient and index visit IDs and report exclusions separately.
For an index admission on day 0 and discharge on day 10, the following
examples isolate the two decisions.

=======================  ========  =====
Return                   Original  Paper
=======================  ========  =====
Emergency on day 35      0         1
Elective on day 20       1         0
Emergency on day 41      0         0
=======================  ========  =====

Next-visit diagnosis
--------------------

.. autoclass:: pyhealth.tasks.bitenet_mimic3.BiteNetDiagnosisMIMIC3

Pass a local copy of the authors'
`two-level ICD-9 hierarchy <https://github.com/Xueping/BiteNet/blob/f9760e58adc3b5c36e934f482a3759533c4c80e9/utils/ontologies/codes_2L.json>`_.
The task reads this file once at construction.

.. code-block:: python

    from pyhealth.tasks import BiteNetDiagnosisMIMIC3

    task = BiteNetDiagnosisMIMIC3(
        hierarchy_path="utils/ontologies/codes_2L.json",
        include_procedures=True,
    )

History retains full codes. For the held-out diagnoses, take four characters
for E codes and three otherwise, then resolve the prefix to a second-level
category. For example, ``25000`` and ``25001`` both set the same ``249-259``
label. An unmapped target raises an error to prevent partial labels.

The multilabel output follows file order and includes all 184 categories
in the linked hierarchy. The released training pipeline builds its label
vocabulary from frequency-filtered diagnoses. Align the category sets and
column order before comparing predictions.

Shared history
--------------

Load admissions and diagnoses_icd, plus procedures_icd for Dx&Tx.
All three tasks assume any cohort-wide frequency filtering has already run.
The final diagnosis-bearing admission supplies the outcome only. Keep up
to ten preceding diagnosis-bearing admissions. The last of these supplies
the sample's visit ID. Patients without a qualifying pair yield no sample.

Day IDs start at one on the first retained admission, with zero reserved
for padding. Set the model's ``max_interval`` above the largest day ID.

For Dx&Tx, use ``include_procedures=True`` and enable ``code_attention=True``
in :class:`~pyhealth.models.BiteNet`. All three tasks combine diagnoses and
procedures in the same visit with distinct ``DX:`` and ``TX:`` prefixes.
