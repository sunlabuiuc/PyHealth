pyhealth.datasets.HIRIDDataset
=============================

Overview and source
-------------------

``HIRIDDataset`` loads the raw tables of
`HiRID version 1.1.1 <https://physionet.org/content/hirid/1.1.1/>`_
through :class:`~pyhealth.datasets.BaseDataset`. The original resource contains
ICU observations, medications and admission information from Bern University
Hospital. Obtain the data through its official access process before using
this loader; the loader does not download or redistribute clinical records.

For sample creation and prediction prompts, see the
:doc:`LabTOP task guide <../tasks/pyhealth.tasks.labtop_hirid>`.

Expected local files
--------------------

The dataset root must contain these extracted files:

* ``general_table.csv``
* ``observation_tables/parquet/`` containing the raw observation Parquet files
* ``pharma_records/parquet/`` containing the raw medication Parquet files

For LabTOP, also place ``hirid_variable_reference.csv`` in the root. The
reference table is used for variable descriptions and units by the processor;
loading raw patient events does not require it. Its location is exposed as
``dataset.variable_reference_path``.

Use the raw-stage Parquet archives. The merged and imputed stages and raw-stage
CSV event archives are not supported by this adapter. The published
``patientid`` identifies an ICU admission rather than a person that can be
linked across admissions; it becomes the PyHealth patient identifier.

Loading and event semantics
---------------------------

.. code-block:: python

    from pyhealth.datasets import HIRIDDataset
    from pyhealth.datasets.hirid import REQUIRED_TABLES
    dataset = HIRIDDataset(
        root="/path/to/hirid/1.1.1",
        tables=list(REQUIRED_TABLES),
        cache_dir="/path/to/local/project-cache",
        num_workers=1,
    )
    patient = dataset.get_patient(dataset.unique_patient_ids[0])
    observations = patient.get_events("observation_tables")
    medication_events = patient.get_events("pharma_records")

All three names in ``REQUIRED_TABLES`` must be provided; missing or unsupported
tables raise ``ValueError``. The loader canonicalizes their order. Its YAML
configuration is ``pyhealth/datasets/configs/hirid.yaml``.

``general_table.admissiontime`` becomes the admission event's ``timestamp``.
Observation ``datetime`` and medication ``givenat`` become event timestamps.
Rows without those event timestamps are removed. Duplicate observations with
the same admission, timestamp and raw variable ID retain the first source row;
medications use the analogous raw medication ID. Observation and medication ID
namespaces are kept separate.

Testing
-------

``tests/core/test_hirid.py`` uses synthetic admissions, reference CSVs and small
Parquet event tables to check loading, timestamp mapping, deterministic
deduplication and table validation.

API
---

.. autoclass:: pyhealth.datasets.HIRIDDataset
    :members:
    :show-inheritance:
