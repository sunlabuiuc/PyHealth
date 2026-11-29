FraminghamDataset
=================

Overview
--------

The Framingham Heart Study teaching dataset covers 4,434 participants with up
to three examinations each (11,627 rows). Neural Fine-Gray (Jeanselme et al.,
CHIL 2023) uses the first examination of every participant to predict
cardiovascular disease (CVD) with death from other causes as a competing risk:
1,157 CVD events, 787 deaths and 2,490 censored participants.

``root`` is a folder holding ``framingham.csv``, one examination per row with
the participant identifier ``RANDID``, the exam day ``TIME``, the 18 baseline
covariates and the first-event columns ``CVD``/``TIMECVD`` and
``DEATH``/``TIMEDTH``. The file ships with the authors' pinned
`DeepSurvivalMachines fork
<https://github.com/Jeanselme/DeepSurvivalMachines/tree/e4b07b3f497f2266eaa71d0e182195e95663d367/dsm/datasets>`_
(``dsm/datasets/framingham.csv``) and with the R package `riskCommunicator
<https://cran.r-project.org/package=riskCommunicator>`_
(``write.csv(riskCommunicator::framingham, "framingham.csv", row.names = FALSE)``).
The loader validates the columns and identifiers, performs no learned
preprocessing, and neither downloads nor redistributes records.

Source: `Neural Fine-Gray: Monotonic neural networks for competing risks
<https://proceedings.mlr.press/v209/jeanselme23a.html>`_ and the
`Framingham teaching dataset <https://biolincc.nhlbi.nih.gov/teaching/>`_.

Use :class:`pyhealth.tasks.CompetingRisksFramingham` (the default task) to
create one baseline sample per participant, then split patients before fitting
:class:`pyhealth.tasks.CompetingRisksPreprocessor`. The end-to-end study,
including the ablations, is ``examples/framingham_competing_risks_neural_fine_gray.py``.

API Reference
-------------

.. autoclass:: pyhealth.datasets.FraminghamDataset
    :members:
    :undoc-members:
    :show-inheritance:
