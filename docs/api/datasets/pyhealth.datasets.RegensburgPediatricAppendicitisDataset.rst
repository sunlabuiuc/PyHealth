pyhealth.datasets.RegensburgPediatricAppendicitisDataset
========================================================

Overview
--------

Public Regensburg Pediatric Appendicitis cohort (782 pediatric admissions, ages
0-18 years, evaluated for suspected acute appendicitis at Children's Hospital
St. Hedwig in Regensburg, Germany, 2016-2021). Provides admission demographics,
clinical signs, routine blood and urine laboratory tests, clinician-recorded
Alvarado and Pediatric Appendicitis Score (PAS) totals, structured ultrasound
findings, three outcome targets (``Diagnosis``, ``Management`` and
``Severity``), and optional multi-view abdominal ultrasound images in
``US_Pictures/``. Patient identifiers are zero-padded as
``us_<US_Number:04d>`` (for example ``us_0101``) when ``US_Number`` is
present, and ``row_<index:04d>`` (for example ``row_0000``) otherwise.

Getting the data
----------------

- **Sources:**
  `UCI Machine Learning Repository ID 938 <https://archive.ics.uci.edu/dataset/938/regensburg+pediatric+appendicitis>`_
  (tabular CSV, CC BY 4.0) and
  `Zenodo 10.5281/zenodo.7711412 <https://doi.org/10.5281/zenodo.7711412>`_
  (concept DOI `10.5281/zenodo.7669214 <https://doi.org/10.5281/zenodo.7669214>`_;
  ``app_data.xlsx`` and ``US_Pictures.zip``, CC BY-NC 4.0).
- **Access:** open public release; no account or data-use agreement.
- **root layout:**

  .. code-block:: text

      regensburg_appendicitis/          <- root
          app_data.xlsx                 (or data.csv from UCI 938)
          US_Pictures/                  (optional, from Zenodo)
              1.1 RLQ_Pathological Lymphnodes.png ...

  Pass ``download=True`` to fetch ``data.csv`` into ``root`` when missing, and
  ``download_ultrasound=True`` with ``download=True`` to also fetch and extract
  ``US_Pictures.zip``. Derived metadata CSVs are written only to
  ``metadata_dir`` under the PyHealth cache.

API Reference
-------------

.. autoclass:: pyhealth.datasets.RegensburgPediatricAppendicitisDataset
    :members:
    :undoc-members:
    :show-inheritance:
