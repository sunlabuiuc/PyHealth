pyhealth.datasets.MedLingoDataset
=================================

Overview
--------

MedLingo is a benchmark of 100 clinical jargon terms (abbreviations and
shorthand) mined from MIMIC-IV discharge notes, introduced by Jia, Sontag and
Agrawal (2025). Each term comes with a one-shot cloze question that gives only a
minimal clinical sentence, so the context does not reveal the answer. It does not
require MIMIC credentialing.

Pass ``download=True`` to fetch ``questions.csv`` into ``root`` from a fixed
commit of the authors' repository, with a SHA-256 check, or download
``datasets/MedLingo/questions.csv`` yourself and pass its folder as ``root``.
The repository has no license, so PyHealth does not bundle the file.

Source: `Diagnosing our datasets (arXiv:2505.15024) <https://arxiv.org/abs/2505.15024>`_,
`data repository <https://github.com/Flora-jia-jfr/diagnosing_our_datasets>`_

Tasks: :doc:`../tasks/pyhealth.tasks.ClinicalJargonExpansion`

API Reference
-------------

.. autoclass:: pyhealth.datasets.MedLingoDataset
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.datasets.medlingo.validate_medlingo_csv

.. autofunction:: pyhealth.datasets.medlingo.download_medlingo
