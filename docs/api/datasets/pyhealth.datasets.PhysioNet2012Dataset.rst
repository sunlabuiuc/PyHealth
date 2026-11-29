pyhealth.datasets.PhysioNet2012Dataset
======================================

Overview
--------

The PhysioNet/Computing in Cardiology Challenge 2012 dataset holds 12,000 ICU
stays of at least 48 hours (sets a, b and c). Each record has up to 37
irregularly sampled vital-sign and lab time series from the first 48 hours,
six descriptors recorded on admission, and outcomes (SAPS-I, SOFA, length of
stay, survival and in-hospital death). It is open access, so
``PhysioNet2012Dataset(root, download=True)`` fetches it (about 20 MB).

For more information see `PhysioNet Challenge 2012
<https://physionet.org/content/challenge-2012/1.0.0/>`_ and Silva et al.,
Computing in Cardiology 2012.

The dataset builds two tables from the raw record files and writes them into
``root``: ``events`` (one row per observation, with ``parameter``, ``value``
and ``minutes`` since ICU admission) and ``patients`` (descriptors and
outcomes). Use it with :class:`~pyhealth.tasks.PhysioNet2012Forecasting` for
irregular time-series forecasting.

For strict mortality-label joins and source integrity checks, pass
``validate=True``. This validates extracted source files and exposes a JSON-safe
``validation_report``. A source manifest tracks selected sets and the names,
sizes and modification times of raw records/outcomes and generated tables.
Unchanged sources reuse existing tables without changing their timestamps,
preserving the dataset cache. Changed, added or deleted sources, selected-set
changes, missing/modified tables or a missing/invalid manifest trigger a rebuild.
Pre-existing tables without a manifest are rebuilt once. A source edit preserving
both size and modification time requires explicit ``prepare_physionet2012``.
Missing labels, duplicate/mismatched RecordIDs, malformed times and nonfinite
source values raise errors. Blank parameters and negative dynamic values are
reported for task-level cleanup. The default remains permissive for datasets
with unavailable outcomes. Use :class:`~pyhealth.tasks.PhysioNet2012DuETTMortality`
for binned last values/counts and explicit training-fitted preprocessing.

On Windows, keep ``cache_dir`` short when long-path support is unavailable:
Dask's nested temporary shuffle paths can exceed the platform's path limit.

``negative_dynamic_rows`` excludes RecordID, blank parameters, and descriptors
recorded at minute zero (including admission Weight). Missing descriptor codes
are not counted. On the audited public A/B/C files these counts are 24/17/242;
the full raw-row audit's 2,247/2,299/2,476 includes negative admission descriptor
values as well. These are different counting definitions, not conflicting
validation results. The definition is also included in ``validation_report``.

API Reference
-------------

.. autoclass:: pyhealth.datasets.PhysioNet2012Dataset
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.datasets.physionet2012.download_physionet2012

.. autofunction:: pyhealth.datasets.physionet2012.prepare_physionet2012

.. autofunction:: pyhealth.datasets.physionet2012.read_record

.. autofunction:: pyhealth.datasets.physionet2012.validate_physionet2012
