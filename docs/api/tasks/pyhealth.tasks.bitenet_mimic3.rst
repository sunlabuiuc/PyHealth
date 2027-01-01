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
The file is external. The pinned BiteNet tree provides no explicit
redistribution license. For the exact file at revision ``f9760e5``, verify
SHA-256 ``c8c6f6beb8e3c0a50b644cec94f30cd23e5d1f54f10b7a5f41a6de174da10e63``.
Passing the path directly prepares an unfiltered schema at construction.

.. code-block:: python

    from pyhealth.tasks import BiteNetDiagnosisMIMIC3

    task = BiteNetDiagnosisMIMIC3(
        hierarchy_path="utils/ontologies/codes_2L.json",
        include_procedures=True,
    )

The task follows
`Peng et al.'s prefix rules <https://github.com/Xueping/BiteNet/blob/f9760e58adc3b5c36e934f482a3759533c4c80e9/utils/icd9_ontology.py#L19-L38>`_.
Use strings to preserve leading zeros. Keep four characters for E codes
and three for numeric and V codes. Each second-level range includes both
endpoints. Singletons such as ``042`` match exactly at the prefix level.

History and frequency counts retain the original code strings. For the
held-out visit, ``25000``, ``250.00`` and ``25001`` set a single ``249-259``
label. Avoid mixing formats when counting occurrences. A visit with no
retained diagnoses cannot supply a target. Malformed or unmapped codes
raise an error during label vocabulary construction or target mapping.
This is stricter than the release's prefix slicing. Matching a prefix
does not validate the complete code against a clinical dictionary.

The unfiltered file contains 184 categories in source order. With events,
the output width is the number of categories represented by retained
diagnoses. For example, if ``042`` occurs three times and ``25000`` and
``25001`` each occur twice, a minimum count of two gives columns
``[249-259, 042]``. At three only ``042`` remains.

Configure vocabulary and visit selection
----------------------------------------

.. autoclass:: pyhealth.tasks.bitenet_mimic3.BiteNetConfig

Supply the dataset's raw event frame at construction. All three tasks
run the same preparation before creating patient samples. For example,
load admissions, diagnoses_icd and procedures_icd for Dx&Tx and use

.. code-block:: python

    from pyhealth.datasets import PatientSplit
    from pyhealth.tasks import BiteNetConfig, BiteNetDiagnosisMIMIC3

    config = BiteNetConfig(
        visit_threshold=2, min_frequency=5, min_valid_visits=2,
        max_history=10, max_procedures=10,
    )
    task = BiteNetDiagnosisMIMIC3(
        hierarchy_path="utils/ontologies/codes_2L.json",
        events=dataset.global_event_df,
        config=config,
        include_procedures=True,
    )
    train, validation, test = dataset.set_task(
        task, split=PatientSplit(ratios=(0.8, 0.1, 0.1), seed=42)
    )

For readmission, pass the same event frame and configuration without
a hierarchy. If preparing several variants, pass the prepared
``schema=task.schema`` instead of events, configuration and hierarchy.
A schema prepared with procedures can also serve diagnosis-only inputs.

.. autoclass:: pyhealth.tasks.bitenet_mimic3.BiteNetProcessor
    :members: process, holdout

Section V-A and the README specify at least two visits. The released
argument parser defaults to four. Both use a frequency threshold of five.
Apply the visit threshold to distinct admissions in diagnoses_icd.
Count occurrences separately for diagnoses and procedures before truncation.
Drop visits with no retained diagnosis and require at least
``min_valid_visits`` remaining visits (two by default).
Only then select the target and cap procedures in each history visit.

The released implementation counts codes before splitting patients, including
target visits. This determines cohort eligibility and vocabulary. The target
visit itself stays out of the history. Section V-A describes the thresholds
without specifying the exact counting population. Diagnosis columns rank
categories by the number of distinct retained codes. Ties follow first
appearance among frequency-ranked codes, using source row order when
available. Verify column alignment before comparing saved predictions.

Patient partitions and the held-out visit
-----------------------------------------

The processor holds out the final eligible visit within each patient.
PyHealth partitions the resulting samples by patient through ``set_task``.
The example follows the paper's 80/10/10 proportions. PyHealth sorts
patient IDs and shuffles once. The release uses two successive scikit-learn
splits. A matching seed does not guarantee identical membership.

Why the vocabulary comes first
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

With ``PatientSplit``, PyHealth normally fits the nested sequence vocabulary
and visit width on training histories. BiteNet's released preprocessing
reverses that order. The vocabulary determines which visits survive, so
changing it can change the prediction target or exclude a patient entirely.
The paper describes the thresholds in Section V-A. The
`released implementation <https://github.com/Xueping/BiteNet/blob/f9760e58adc3b5c36e934f482a3759533c4c80e9/dataset/dataset.py#L55-L119>`_
establishes the counting order used here.

With event-based preparation, each retained code keeps a distinct embedding
row across partitions. Refitting on training histories could collapse
distinct evaluation codes into the same unknown token or truncate a longer
visit. Reserving a row does not train it. A code absent from training inputs
receives no code-specific learning signal from those inputs.

Report this as cohort-wide preprocessing when comparing results. Evaluation
patients contribute to code counts and visit width. Each patient's final
visit supplies the outcome, and its codes and timestamp stay out of that
patient's history features.

Shared history
--------------

Load admissions and diagnoses_icd, plus procedures_icd for Dx&Tx.
For unfiltered examples omit both events and config.
The final diagnosis-bearing admission supplies the outcome only. Keep up
to ten preceding diagnosis-bearing admissions. The last of these supplies
the sample's visit ID. Patients without a qualifying pair yield no sample.

Day IDs start at one on the first retained admission, with zero reserved
for padding. Set the model's ``max_interval`` above the largest day ID.

For Dx&Tx, use ``include_procedures=True`` and enable ``code_attention=True``
in :class:`~pyhealth.models.BiteNet`. All three tasks combine diagnoses and
procedures in the same visit with distinct ``DX:`` and ``TX:`` prefixes.

Reproduction metrics
--------------------

Use the functions in ``examples/bitenet_mimic3.py`` on the complete held-out
set. Keep diagnosis label and prediction columns in the same order. The
`released evaluator <https://github.com/Xueping/BiteNet/blob/f9760e58adc3b5c36e934f482a3759533c4c80e9/utils/evaluation.py#L53-L83>`_
rounds results to four decimal places. The example retains full precision
until reporting.

* Readmission uses trapezoidal area under the precision–recall curve.
  PyHealth's binary ``pr_auc`` uses average precision. Report these separately.
  The example requires both outcome classes.
* Diagnosis uses the mean of each patient's hits divided by the smaller of
  k and the number of true categories. One hit among two true categories at
  k = 5 scores 0.5. PyHealth's standard precision@5 divides by five for a
  vocabulary of at least five categories. The example also reports the
  population standard deviation across patients. It rejects empty targets
  because their denominator is zero. When k reaches or exceeds the filtered
  vocabulary size, every category is selected and every valid target scores
  1. Report the vocabulary size alongside these scores.

Run the supervised example
--------------------------

From a PyHealth checkout, set ``MIMIC3_ROOT`` to the authorized MIMIC-III 1.4
directory containing PATIENTS, ADMISSIONS, ICUSTAYS, DIAGNOSES_ICD and
PROCEDURES_ICD as compressed CSV files. Set ``HIERARCHY`` to the local
``codes_2L.json`` file. Use a private directory for the PyHealth cache
with ``--cache-dir`` if the default location is unsuitable.

.. code-block:: bash

    python -m examples.bitenet_mimic3 "$MIMIC3_ROOT" --task diagnosis --hierarchy "$HIERARCHY"
    python -m examples.bitenet_mimic3 "$MIMIC3_ROOT" --task diagnosis --hierarchy "$HIERARCHY" --procedures
    python -m examples.bitenet_mimic3 "$MIMIC3_ROOT" --task original
    python -m examples.bitenet_mimic3 "$MIMIC3_ROOT" --task original --procedures
    python -m examples.bitenet_mimic3 "$MIMIC3_ROOT" --task paper
    python -m examples.bitenet_mimic3 "$MIMIC3_ROOT" --task paper --procedures

The final JSON line reports aggregate test metrics and train, validation
and test sizes in that order. A single-class readmission test set yields
a null PR-AUC with a reason. Validation is reserved. The example scores
the final epoch once and writes no predictions or checkpoints.

The task option selects the outcome definition. Both readmission tasks
use the same training settings. The
`paper (Section V-B) <https://arxiv.org/abs/2009.13252>`_ specifies ten
epochs with RMSprop. This example follows the
`release README <https://github.com/Xueping/BiteNet/blob/f9760e58adc3b5c36e934f482a3759533c4c80e9/README.md>`_
for five epochs, one layer and sinusoidal day encoding. It uses the
`released model's optimizers <https://github.com/Xueping/BiteNet/blob/f9760e58adc3b5c36e934f482a3759533c4c80e9/BiteNet/model_mh.py>`_
with learning rate 0.001, RMSprop for diagnosis and Adam for readmission.
The model uses 128 embedding dimensions, dropout 0.1, batch size 32,
code attention, feature-wise pooling and the reference encoder and
embeddings. Four heads divide the embedding width evenly. The release
argument parser's default of five heads does not.

Use ``--epochs``, ``--visit-threshold`` and ``--seed`` to change the defaults
of 5, 2 and 42. The seed controls the patient split and PyTorch RNG.
The release orders same-day admissions by first diagnosis row. PyHealth
uses admission timestamps so that earlier visits precede later targets.
For tied procedure counts, vocabulary order follows the first diagnosis
row of each patient and visit, then procedure row order within the visit.
