pyhealth.tasks.keep
===================

Clinical histories and sparse patient-level co-occurrence inputs for KEEP.

Use ``examples/keep_mimic_preprocessing.py`` for its ICD-10/two-admission
profile; use ``KeepConditionHistoryTask`` for diagnosis identity, OMOP concept
mapping and ancestor roll-up with configurable diagnosis/admission support.

Configuration
-------------

Use ``mimic3_keep.yaml`` with ``MIMIC3Dataset(config_path=...)``, or
``mimic4_keep.yaml`` with ``MIMIC4Dataset(ehr_config_path=...)``; both configs
are in ``pyhealth/datasets/configs/``. Load ``diagnoses_icd`` in the reader.

MIMIC-III requires ``row_id``; MIMIC-IV requires ``hadm_id`` and ``seq_num``
for diagnosis identity. The latter are non-null in the
`MIMIC-IV schema <https://mimic.mit.edu/docs/iv/modules/hosp/diagnoses_icd.html>`_.
Missing identity raises ``ValueError`` and stops task generation. A missing
ICD code or version instead retains its unmapped diagnostic.

Unlike ``mimic4_ehr.yaml``, ``mimic4_keep.yaml`` omits the admissions inner
join. Diagnoses without a matching admission record remain available; the
task resolves admission times separately and leaves their timestamps unset.
A present admission ID does not guarantee a matching admission record.
This policy's reproduction fidelity remains unresolved; see
`#1802 <https://github.com/sunlabuiuc/PyHealth/issues/1802>`_.

The OMOP condition table must expose ``condition_occurrence_id``,
``condition_concept_id``, ``condition_source_value``, ``visit_occurrence_id``
and its timestamp. Packaged ``omop.yaml`` omits the diagnosis ID and source
value. The `OMOP example <https://github.com/sunlabuiuc/PyHealth/blob/master/examples/omop_keep_cooccurrence_matrix.py>`_
contains a usable ``OMOP_CONFIG``. Generate its synthetic cohort and
``/tmp/keep-omop/omop/omop_condition_ids.yaml``, then pass that file through
``OMOPDataset(config_path=...)``:

.. code-block:: console

    python -m examples.omop_keep_cooccurrence_matrix --workdir /tmp/keep-omop

The MIMIC task filters ICD targets to valid standard Condition concepts.
The OMOP builder uses the caller's ``icd_mapper``; unmapped reasons and
strict roll-up errors can therefore differ between these paths.

Occurrence options
------------------

Both counting methods apply these options after mapping and ancestor roll-up:

.. list-table::
   :header-rows: 1

   * - Option
     - Behavior
   * - ``min_occurrences=2``
     - Positive integer support threshold for a target within one patient.
   * - ``occurrence_unit="diagnosis"``
     - Counts distinct diagnoses, unioning converging targets within each event.
   * - ``occurrence_unit="admission"``
     - Counts distinct admissions; mapped rows need a usable admission ID.

OMOP visit IDs used in admission mode must represent admissions. Raw counts
retain prevalence diagonals, the supplied concept order and unobserved zero rows.

Example
-------

With the KEEP reader config, an OMOP vocabulary and a roll-up processor:

.. code-block:: python

    from pyhealth.tasks import KeepConditionHistoryTask

    task = KeepConditionHistoryTask(
        mimic_version=4, vocabulary=vocabulary, vocabulary_release=release,
    )
    histories = dataset.set_task(task)
    result = task.build_cooccurrence(
        histories, rollup=processor, concept_ids=sorted(processor.retained_codes),
    )

Runnable synthetic `MIMIC-III <https://github.com/sunlabuiuc/PyHealth/blob/master/examples/mimic3_keep_cooccurrence_matrix.py>`_
and `MIMIC-IV <https://github.com/sunlabuiuc/PyHealth/blob/master/examples/mimic4_keep_cooccurrence_matrix.py>`_
examples document the shared vocabulary fixture and accept ``--train``.

API Reference
-------------

.. py:module:: pyhealth.tasks.keep

.. autofunction:: pyhealth.tasks.keep.build_keep_omop_ancestor_rollup

.. autoclass:: pyhealth.tasks.keep.KeepConditionHistoryTask
    :members: build_cooccurrence
    :no-inherited-members:

.. autoclass:: pyhealth.tasks.keep.KeepCooccurrenceResult

.. autofunction:: pyhealth.tasks.keep.build_keep_cooccurrence
