MGUS2Dataset
============

.. autoclass:: pyhealth.datasets.MGUS2Dataset
    :members:
    :show-inheritance:

The ``mgus2`` table of the R
`survival <https://cran.r-project.org/package=survival>`_ package follows
1,384 Mayo Clinic patients after a diagnosis of monoclonal gammopathy of
undetermined significance. Each patient has one row with six covariates
recorded at diagnosis, the months to progression to a plasma cell malignancy
and the months to death. Of these patients, 115 progress, 860 die without
progression and 409 are censored, so the event of interest is rare and the
competing event is common.

The table is distributed under the LGPL (version 2 or later) and needs no
account. Download the
`CSV export <https://vincentarelbundock.github.io/Rdatasets/csv/survival/mgus2.csv>`_
or write it from R with
``write.csv(survival::mgus2, "mgus2.csv", row.names = FALSE)``, and pass the
folder that holds ``mgus2.csv`` as ``root``. The loader reads this local file
and downloads nothing.

The CSV is checked when the dataset is created. Every configured column must
appear once, every row needs a patient id and an id may not repeat. Features
and labels come from
:class:`~pyhealth.tasks.competing_risks_mgus2.CompetingRisksMGUS2`.
