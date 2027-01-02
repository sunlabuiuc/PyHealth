pyhealth.datasets.MIMICCXRReportDataset
=======================================

Overview
--------

MIMIC-CXR pairs chest X-rays with the free-text radiology reports written for
them. This dataset reads the images and metadata of
`MIMIC-CXR-JPG <https://physionet.org/content/mimic-cxr-jpg/2.1.0/>`_ and the
reports of `MIMIC-CXR <https://physionet.org/content/mimic-cxr/2.1.0/>`_
(``mimic-cxr-reports.zip``), both credentialed, and keeps the *findings*
section of each report: the target of radiology report generation.

It applies the cohort of Boag et al., "Baselines for Chest X-Ray Report
Generation" (ML4H @ NeurIPS 2019, `PMLR 116:126-140
<https://proceedings.mlr.press/v116/boag20a.html>`_): AP views only (configurable),
one image per study, and only studies whose report has a non-empty findings
section. ``require_images=True`` (the default) also drops images that are not
on disk, so a downloaded subset of MIMIC-CXR-JPG works.

Compared with :class:`~pyhealth.datasets.MIMIC4CXRDataset`, which loads image
metadata and CheXpert/NegBio labels but no report text, this dataset adds the
report findings and the report-generation cohort. Use it with
:class:`~pyhealth.tasks.CXRReportGeneration`.

.. code-block:: python

    from pyhealth.datasets import MIMICCXRReportDataset, PatientSplit
    from pyhealth.tasks import CXRReportGeneration

    dataset = MIMICCXRReportDataset(root="/data/mimic-cxr")
    train, val, test = dataset.set_task(
        CXRReportGeneration(image_features_path="features.npz"),
        split=PatientSplit(ratios=(0.7, 0.1, 0.2), seed=0),
    )

API Reference
-------------

.. autoclass:: pyhealth.datasets.MIMICCXRReportDataset
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.datasets.mimic_cxr_report.prepare_mimic_cxr_report

.. autofunction:: pyhealth.datasets.mimic_cxr_report.parse_findings
