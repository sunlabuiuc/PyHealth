
pyhealth.tasks.diagnosis_evidence_retrieval
===========================================

Usage
-----

This task prepares diagnosis-specific historical clinical notes
for downstream evidence retrieval models. It requires reviewed
diagnosis queries associated with index radiology reports.

.. code-block:: python

    from pyhealth.datasets import MIMIC3Dataset
    from pyhealth.tasks import DiagnosisEvidenceRetrievalMIMIC3

    dataset = MIMIC3Dataset(
        root="/path/to/mimiciii",
        tables=["noteevents"],
    )

    task = DiagnosisEvidenceRetrievalMIMIC3(
        reviewed_queries=[
            {
                "patient_id": "1",
                "index_note_id": "105",
                "diagnosis": "stroke",
            }
        ],
        min_prior_notes=8,
        max_notes=40,
        strict_availability=True,
        deduplication="exact",
        evidence_type="risk",
    )

    samples = dataset.set_task(task, num_workers=1)

The patient and report identifiers above are illustrative and
must be replaced with valid reviewed records.

The task returns historical notes, source note identifiers,
diagnosis queries, temporal metadata, and deduplication audit
information. It does not generate ground-truth relevance labels.

The ``evidence_type`` parameter accepts ``"risk"`` or ``"sign"``
as a label for downstream evidence retrieval. It is included
in the output sample and record identifier but does not change
historical note selection or deduplication. Downstream retrieval
models are responsible for evidence-specific ranking or extraction.

Report Integrity Verification
-----------------------------

Reviewed queries may optionally include ``report_hash``
to verify that the index radiology report has not changed.

For compatibility with the original research pipeline,
the hash is computed from the UTF-8 encoded JSON-serialized
report text, rather than the raw report text.

.. code-block:: python

    import hashlib
    import json

    report_text = "Synthetic radiology report."

    report_hash = hashlib.sha256(
        json.dumps(
            report_text,
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        ).encode("utf-8")
    ).hexdigest()

Include the resulting hexadecimal digest in the
``report_hash`` field of the reviewed query. Use the exact
report text without additional normalization or modification.

Dataset Requirements
--------------------

The task requires original chart-time provenance, chart dates,
and note error indicators for conservative temporal filtering.

Missing chart times are imputed as midnight by the MIMIC-III
dataset loader. The additional chart-time provenance indicator
allows the task to distinguish genuine midnight timestamps
from imputed timestamps.

If the source NOTEEVENTS table does not contain an ISERROR
column, the dataset loader supplies a null error indicator.

The default MIMIC-III configuration uses an inner join with
ADMISSIONS, which excludes notes without admission identifiers.

To retain these historical notes, copy
``pyhealth/datasets/configs/mimic3.yaml`` to a separate file,
such as ``mimic3_longitudinal.yaml``.

In the ``noteevents`` section, change the ADMISSIONS join
from ``how: inner`` to ``how: left``, leaving all other
configuration fields unchanged.

Pass the modified configuration when creating the dataset:

.. code-block:: python

    dataset = MIMIC3Dataset(
        root="/path/to/mimiciii",
        tables=["noteevents"],
        config_path="/path/to/mimic3_longitudinal.yaml",
    )

.. note::

    Different dataset configurations use separate caches.
    If an existing cache lacks the required note metadata
    or chart-time provenance, rebuild that cache before
    using this task.

Runnable Example
----------------

A runnable synthetic example with an evaluated deduplication
ablation is available at:

``examples/mimic3_diagnosis_evidence_retrieval_transformers.py``.

The example uses ``evidence_type="risk"`` and evaluates
historical note retrieval using risk-factor queries and
pretrained Bio_ClinicalBERT embeddings through PyHealth's
existing TransformersModel.

Reference
---------

`Retrieving Evidence from EHRs with LLMs: Possibilities and Challenges
<https://arxiv.org/abs/2309.04550>`_

API Reference
-------------

.. autoclass:: pyhealth.tasks.diagnosis_evidence_retrieval.DiagnosisEvidenceRetrievalMIMIC3
    :members: task_name, input_schema, output_schema
    :special-members: __call__
    :show-inheritance:
