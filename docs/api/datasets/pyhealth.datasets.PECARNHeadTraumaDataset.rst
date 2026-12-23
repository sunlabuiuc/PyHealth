pyhealth.datasets.PECARNHeadTraumaDataset
=========================================

Overview
--------

Loader for a user's locally obtained copy of the Pediatric Emergency Care
Applied Research Network (PECARN) traumatic brain injury Public Use Dataset
(43,399 pediatric emergency department encounters, ages 0-18 years;
Kuppermann et al., *The Lancet* 2009). Preserves official PECARN data-dictionary
columns and skip-logic codes (``92`` = Not Applicable, ``91`` = Pre-verbal) in
a derived metadata CSV written strictly to ``metadata_dir`` under the PyHealth
cache.

Getting the data
----------------

- **Source:** `PECARN Datasets <https://pecarn.org/datasets/>`_ (TBI Public Use
  Dataset).
- **Access:** Free upon submitting the PECARN Data Use Agreement. PyHealth
  never downloads or bundles patient records; pass the directory holding your
  local CSV copy via ``root``. Note that the PECARN Data Use Agreement bars
  using the study name in paper titles.
- **root layout:**

  .. code-block:: text

      pecarn_tbi/                       <- root
          TBI PUD 10-08-2013.csv        (or pass csv_filename=...)

API Reference
-------------

.. autoclass:: pyhealth.datasets.PECARNHeadTraumaDataset
    :members:
    :undoc-members:
    :show-inheritance:
