pyhealth.datasets.VitalDBDataset
================================

Overview
--------

`VitalDB <https://physionet.org/content/vitaldb/1.0.0/>`_ contains 6,388
surgical cases of 6,090 subjects from Seoul National University Hospital
(`Lee et al., Scientific Data 2022
<https://doi.org/10.1038/s41597-022-01411-5>`_). Each case has a recording with
waveforms (arterial pressure, ECG, photoplethysmogram) at up to 500 Hz and
numeric vital signs, plus one row of clinical data. The dataset is open access
under the CC BY 4.0 license.

A patient is a subject, and each operation of the subject is one ``cases``
event, so patient-level splits keep repeated operations together. Recordings
are read lazily with the ``vitaldb`` package
(``pip install vitaldb``).

Setup
-----

The full release is 95 GB, but any subset of the recordings works. For example,
to get the clinical data and the first case:

.. code-block:: bash

    base=https://physionet.org/files/vitaldb/1.0.0
    wget -P vitaldb $base/clinical_data.csv
    wget -P vitaldb/vital_files $base/vital_files/0001.vital

API Reference
-------------

.. autoclass:: pyhealth.datasets.VitalDBDataset
    :members:
    :undoc-members:
    :show-inheritance:
