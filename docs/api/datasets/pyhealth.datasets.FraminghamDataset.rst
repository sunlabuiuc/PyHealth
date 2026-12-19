FraminghamDataset
=================

.. autoclass:: pyhealth.datasets.FraminghamDataset
    :members:
    :show-inheritance:

The Framingham teaching dataset follows 4,434 participants of the Framingham
Heart Study for 24 years. A participant has one row for each of up to three
exams, 11,627 rows in all, with the covariates measured at that exam, the day
of cardiovascular disease and the day of death. Of the participants, 1,157
have cardiovascular disease, 787 die without it and 2,490 are censored. The
Neural Fine-Gray paper reports its Framingham results on this table.

The table comes from
`NHLBI BioLINCC <https://biolincc.nhlbi.nih.gov/teaching/>`_. It is anonymized
and is meant for teaching, not for publication. The paper reads the
`CSV copy <https://raw.githubusercontent.com/Jeanselme/DeepSurvivalMachines/e4b07b3f497f2266eaa71d0e182195e95663d367/dsm/datasets/framingham.csv>`_
in the DeepSurvivalMachines fork of its authors. The R package
`riskCommunicator <https://cran.r-project.org/package=riskCommunicator>`_
(GPL 3) holds the same table, and
``write.csv(riskCommunicator::framingham, "framingham.csv", row.names = FALSE)``
writes it. Pass the folder that holds ``framingham.csv`` as ``root``. The
loader reads this local file and downloads nothing.

The CSV is checked when the dataset is created. Every configured column must
appear once, every row needs a participant id and an exam period, and a
participant may not have two rows for the same period. Each exam becomes one
event of the participant. The baseline exam, the features and the labels come
from
:class:`~pyhealth.tasks.competing_risks_framingham.CompetingRisksFramingham`.
