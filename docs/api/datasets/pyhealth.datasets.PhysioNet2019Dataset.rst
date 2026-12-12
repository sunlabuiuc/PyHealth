pyhealth.datasets.PhysioNet2019Dataset
======================================

Overview
--------

The PhysioNet/Computing in Cardiology Challenge 2019 dataset contains 40,336
ICU stays collected across two hospitals (Hospital A: 20,336; Hospital B:
20,000), totaling 1,552,210 hourly records (7.3% septic patients, 1.8%
positive hours). Each record is a pipe-separated wide table with 8 vital signs,
26 intermittently sampled laboratory tests, 5 static admission descriptors,
elapsed ICU hour (``ICULOS``), and hourly ``SepsisLabel`` (set to 1 starting
6 hours before clinical onset). The dataset is open access (CC BY 4.0), so
``PhysioNet2019Dataset(root, download=True)`` fetches it without credentials.

For more information see `PhysioNet Challenge 2019
<https://physionet.org/content/challenge-2019/1.0.0/>`_ and Reyna et al.,
Critical Care Medicine 2020.

The dataset streams the raw ``.psv`` stay files once into three tables written
into ``root``:

- ``events``: non-NaN hourly vital-sign and laboratory observations only
  (preserving informative missingness / MNAR without forced imputation).
- ``labels``: one row per patient-hour with ``sepsis_label``, preserving hours
  where all dynamic variables are NaN.
- ``patients``: one row per stay holding ``hospital`` (``"A"`` or ``"B"``),
  static descriptors, ``num_hours``, ``sepsis``, and ``first_sepsis_hour``.

Use it with :class:`~pyhealth.tasks.PhysioNet2019Sepsis` for early ICU sepsis
prediction (supporting both Raindrop-style random splits and cross-hospital
generalization).

API Reference
-------------

.. autoclass:: pyhealth.datasets.PhysioNet2019Dataset
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.datasets.physionet2019.download_physionet2019

.. autofunction:: pyhealth.datasets.physionet2019.prepare_physionet2019

.. autofunction:: pyhealth.datasets.physionet2019.parse_wide_hourly_record
