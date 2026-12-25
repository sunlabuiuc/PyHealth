pyhealth.tasks.CXRReportGeneration
==================================

Generate the findings section of a chest X-ray report from the image, as in
Boag et al., "Baselines for Chest X-Ray Report Generation" (`PMLR 116:126-140
<https://proceedings.mlr.press/v116/boag20a.html>`_). Each study of
:class:`~pyhealth.datasets.MIMICCXRReportDataset` becomes one sample with the
image (or a precomputed feature vector, so that all report generators share
one image encoder as in the paper), the tokenized findings as a ``"sequence"``
target framed by ``<start>`` and ``<end>``, and the full reference text for
scoring with :mod:`pyhealth.metrics.report_generation`.

.. autoclass:: pyhealth.tasks.cxr_report_generation.CXRReportGeneration
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.tasks.cxr_report_generation.tokenize_report
