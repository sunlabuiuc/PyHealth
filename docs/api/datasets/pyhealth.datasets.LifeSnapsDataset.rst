pyhealth.datasets.LifeSnapsDataset
===================================

LifeSnaps (Yfantidou et al., Scientific Data 2022) is a 4-month, in-the-wild
multimodal dataset from 71 participants wearing Fitbit Sense smartwatches:
hourly sensor streams (steps, heart rate, calories, distance, skin
temperature), surveys (demographics, IPIP-50 personality), and scored STAI
stress reports. It is openly distributed under CC BY 4.0.

Download ``rais_anonymized.zip`` from `Zenodo
<https://zenodo.org/records/7229547>`_, unzip it, and pass the
``rais_anonymized`` directory as ``root``. On first use the loader keeps only
*complete* participant-days (exactly hours 0..23 after de-duplication),
following Yang, Yu & Sano (CHIL 2025,
`PMLR v287 <https://proceedings.mlr.press/v287/yang25a.html>`_), and derives
the binary daily stress label from the scored STAI category. Label-derived
fields are kept out of model inputs by the companion task
:class:`pyhealth.tasks.StressDetectionLifeSnaps`.

Above average maps to 1, and Average or Below average maps to 0. Empty or
missing STAI categories remain unlabeled; unknown nonempty categories raise
``ValueError``. An input with no complete days also raises a clear error.
Missing raw source files raise ``FileNotFoundError`` with the expected path;
empty files and missing required columns raise ``ValueError`` identifying the
file and, for missing columns, their names. Failed preparation does not write
partial prepared tables.

``num_workers=1`` (the default) uses synchronous event conversion and the
existing sequential task/processor paths. It does not start a Dask server.
The same YAML loading and event transformation are executed; larger worker
counts retain distributed processing.

.. autoclass:: pyhealth.datasets.LifeSnapsDataset
    :members:
    :undoc-members:
    :show-inheritance:
