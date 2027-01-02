pyhealth.datasets.PPMIDataset
=============================

Multimodal Parkinson's disease cohort loader for the Parkinson's Progression
Markers Initiative (PPMI) and harmonized Parkinson's Disease Biomarkers Program
(PDBP) tables used in `Makarious et al. (npj Parkinson's Disease 2022)
<https://doi.org/10.1038/s41531-022-00288-w>`_.

Access to real PPMI and PDBP multimodal data is restricted and requires an
approved Data Use Agreement via `PPMI LONI <https://www.ppmi-info.org/access-data-specimens/download-data>`_
and `AMP-PD <https://amp-pd.org/>`_. Use :func:`~pyhealth.datasets.generate_synthetic_ppmi`
or :func:`~pyhealth.datasets.write_ppmi_fixture` for offline testing and
development.

.. autoclass:: pyhealth.datasets.PPMIDataset
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.datasets.ppmi.infer_ppmi_modality_columns

.. autofunction:: pyhealth.datasets.ppmi.merge_ppmi_tables

.. autofunction:: pyhealth.datasets.ppmi.write_ppmi_fixture

.. autofunction:: pyhealth.datasets.ppmi.generate_synthetic_ppmi
