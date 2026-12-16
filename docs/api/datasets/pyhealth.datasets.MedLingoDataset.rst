pyhealth.datasets.MedLingoDataset
=================================

Overview
--------

MedLingo has 100 clinical abbreviations and shorthand terms mined from
MIMIC-IV discharge notes, each asked as a one-shot cloze question with a
minimal clinical sentence. It was built for *Diagnosing our datasets: How
does my language model learn clinical information?* (Jia, Sontag and
Agrawal, CHIL 2025). No MIMIC credentialing is needed. Download
``datasets/MedLingo/questions.csv`` from the authors' repository and pass
the folder that holds it as ``root``; the file has no license, so PyHealth
does not bundle it. Use it with
:class:`~pyhealth.tasks.ClinicalJargonExpansion` and
:class:`~pyhealth.models.ClinicalJargonLLM`.

Source: `MedLingo <https://github.com/Flora-jia-jfr/diagnosing_our_datasets>`_,
`paper <https://arxiv.org/abs/2505.15024>`_

API Reference
-------------

.. autoclass:: pyhealth.datasets.MedLingoDataset
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.datasets.medlingo.check_medlingo_file
