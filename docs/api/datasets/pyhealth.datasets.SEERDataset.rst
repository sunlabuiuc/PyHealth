pyhealth.datasets.SEERDataset
=============================

Overview
--------

SEER is the U.S. National Cancer Institute's population-based cancer registry
program. ``SEERDataset`` loads a case listing exported from the SEER*Stat
client as one ``seer`` event per tumor record, for the fixed-horizon survival
benchmark of Hegselmann et al. (MLHC 2018).

Source: `SEER Research Data <https://seer.cancer.gov/data/access.html>`_ ·
Paper: `Hegselmann et al., 2018 <https://proceedings.mlr.press/v85/hegselmann18a.html>`_

Getting the data
----------------

1. Request the SEER Research Data at https://seer.cancer.gov/data/access.html
   and sign the data use agreement. Access is free.
2. In SEER*Stat, run a case listing session on the cohort. The paper uses
   malignant lung or breast tumors diagnosed 2004-2009.
3. Include *Patient ID*, *Year of diagnosis*, *Survival months* and
   *SEER cause-specific death classification* (required),
   *Vital status recode (study cutoff used)* for the all-cause label, and
   the predictors listed in ``pyhealth/datasets/configs/seer.yaml``.
4. Export with *Matrix > Export > Results as Text File*, variable names in the
   first line, into an empty folder. Pass that folder as ``root``.

Any delimiter works. Column names are normalized, for example
``CS tumor size (2004-2015)`` becomes ``cs_tumor_size_2004_2015``.

The agreement does not allow sharing patient-level data. Keep ``root``,
``cache_dir`` and trained weights in approved storage.

.. code-block:: python

    from pyhealth.datasets import SEERDataset
    from pyhealth.tasks import SEERSurvivalPrediction

    dataset = SEERDataset(root="/data/seer/lung", cache_dir="/data/seer/cache")
    split = dataset.temporal_split(train_years=(2004, 2007), test_years=(2008, 2009))
    train, valid, test = dataset.set_task(
        SEERSurvivalPrediction(horizon_months=12), split=split
    )

``examples/seer_survival_prediction_mlp.py`` runs the benchmark, and runs on
generated data with ``--synthetic``.

API Reference
-------------

.. autoclass:: pyhealth.datasets.SEERDataset
    :members:
    :undoc-members:
    :show-inheritance:

.. autofunction:: pyhealth.datasets.seer.prepare_seer

.. autofunction:: pyhealth.datasets.seer.normalize_seer_column
