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

Pass ``validate=True`` for strict source checks before loading. Missing records
or outcomes, duplicate or mismatched RecordIDs, malformed rows or times, and
nonfinite values raise errors; blank parameters and negative measurements are
only counted, in the JSON-safe ``validation_report``. With validation on, a
source manifest (selected sets plus file names, sizes and modification times)
rebuilds the tables when sources, sets or tables change or the manifest is
missing, and otherwise reuses them, so the dataset cache stays valid. Edits that
keep a file's size and modification time are not detected; call
``prepare_physionet2012`` to rebuild. The default, ``validate=False``, keeps the
previous permissive behavior for releases without outcomes. Use
:class:`~pyhealth.tasks.PhysioNet2012DuETTMortality` for binned last values and
observation counts.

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
