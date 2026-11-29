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

``sequential_events=True`` (the default for this dataset) runs event
conversion in the calling process under Dask's synchronous scheduler, so no
local cluster and no listening socket are required. The same YAML loading and
event transformation are executed. Pass ``sequential_events=False`` for the
distributed path, which remains the default for every other dataset.

PyHealth already contains :class:`pyhealth.models.CLIPStress`, an independent
implementation of the same paper. This dataset and its task fill a different
gap: they bring raw LifeSnaps files through PyHealth's data layer, which the
existing examples bypass by loading prepared archives.

.. autoclass:: pyhealth.datasets.LifeSnapsDataset
    :members:
    :undoc-members:
    :show-inheritance:
