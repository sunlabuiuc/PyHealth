LightGBM ICU LOS: partial reproduction and earlier prediction
=============================================================

This example reproduces only a small LOS-prediction component of
`Decision-Informed Online Conformal Prediction for ICU Resource Allocation
<https://proceedings.mlr.press/v340/dronavajjala26a.html>`_. It is **not a
reproduction of DICA's allocation, coverage, regret or Price-of-Coverage results**.
LightGBM is an upstream predictor in that paper, not its novel allocation method.

Setup and entry point
---------------------

Use Python 3.12 or 3.13 in a fresh virtual environment in this patched checkout:

.. code-block:: bash

    python3 -m venv .venv
    . .venv/bin/activate
    python -m pip install -e ".[lightgbm]" pytest
    OMP_NUM_THREADS=1 python examples/mimic4_icu_los_lightgbm.py \
        --output-dir /tmp/los_synthetic

This runs both studies using five invented patients and temporary CSV fixtures.
It downloads nothing. The output directory must be new or empty. Use
``--study configurations`` or ``--study windows`` to run just one study.
The example uses the shared ``SampleDataset``/``create_sample_dataset`` and
``LightGBMModel`` APIs. Its private CSV helpers are not a newly registered
PyHealth dataset or task, and do not invoke ``MIMIC4Dataset``.

For locally downloaded `MIMIC-IV Demo v2.2
<https://physionet.org/content/mimic-iv-demo/2.2/>`_ tables:

.. code-block:: bash

    OMP_NUM_THREADS=1 python examples/mimic4_icu_los_lightgbm.py \
        --mimic-root /path/to/mimic-iv-demo-2.2 \
        --output-dir /tmp/los_demo

The root must contain ``hosp/patients.csv[.gz]``, ``icu/icustays.csv[.gz]``,
``icu/d_items.csv[.gz]`` and ``icu/chartevents.csv[.gz]``. Supply one plain or
compressed version of each table, not both. Documentation of the original tables:
`MIMIC-IV ICU module <https://mimic.mit.edu/docs/iv/modules/icu/>`_ and
`patients <https://mimic.mit.edu/docs/iv/modules/hosp/patients/>`_. The example
validates required columns and uses only those columns. No credentials or clinical
records are included in the repository. Unit tests use invented records only.

Cohort and prediction target
----------------------------

Adults with valid ICU endpoints and total ICU LOS **strictly greater than 24h**
are retained. Total LOS is ``(outtime-intime).total_seconds()/3600``.
Conflicting duplicate stays and inconsistent joins are excluded; exact copies
are collapsed. Different eligible stays remain separate samples. Approximate age
is ``anchor_age + admission_year - anchor_year``. Age metadata is deidentified.

Fifteen predictors are age, gender, first care unit, and mean/min/max/last for
heart rate (220045), respiratory rate (220210), and SpO2 (220277). All timestamps
remain outside the feature matrix. Available observations require
``intime <= charttime <= prediction_time`` and
``charttime <= storetime <= prediction_time``. The most recently stored version
known at prediction time is used; conflicting ties, invalid units and implausible
values are omitted. Numeric NaNs remain missing; category mappings are fitted
only on fitting patients, with unseen categories mapped to -1. IDs are used only
for joins, tracking and grouping. There is no numeric scaling or imputation.

Three-configuration comparison
------------------------------

Patients are randomly split 70% training / 15% calibration / remainder test
(seed 42), with rounding by patient count. Within training, 20% of patients are
validation (seed 43). Dates shifted independently across patients do not define
chronological order. The configurations are:

.. list-table:: Fixed candidates
   :header-rows: 1

   * - Name
     - Leaves
     - Minimum leaf samples
     - Trees
     - Learning rate
   * - Small
     - 3
     - 10
     - 100
     - 0.03
   * - Medium
     - 7
     - 8
     - 150
     - 0.05
   * - Larger
     - 15
     - 5
     - 200
     - 0.05

Validation MAE selects one candidate. The encoder and model are refitted on outer
training, then test MAE/RMSE are computed once, alongside an outer-training-mean
baseline. Calibration is never fitted or scored. A checkpoint is reloaded and
verified on training predictions. Negative LOS predictions are clipped to zero
by the example, not by the general model.

The recorded demo selected Small (validation MAE 59.29h; others 68.75h and 70.92h).
Training contained 82 stays/61 patients, including internal fit 65/48 and validation
17/13. Calibration had 18/13, test 17/14. Test MAE/RMSE were **79.87h/132.38h**;
the training-mean baseline (89.62h) gave **81.10h/129.15h**. Lower MAE but higher
RMSE is mixed evidence: **do not claim LightGBM outperformed the baseline**.

Earlier observation windows
---------------------------

The window study fixes Small and recomputes the same predictors at 6, 12 and 24h.
It uses only the original training patients, with identical patient folds (seed
44) and labels at every window. Five folds are used for demo data, three for tiny
synthetic fixtures. Each fold refits its own category encoder. The target stays
TOTAL LOS, not remaining LOS. The cohorts are matched by requiring LOS >24h in
all arms; this conditions on future survival in ICU and does not represent all
patients present at 6h. Outcomes are never predictors.

.. code-block:: bash

    OMP_NUM_THREADS=1 python examples/mimic4_icu_los_lightgbm.py \
        --mimic-root /path/to/mimic-iv-demo-2.2 --study windows \
        --output-dir /tmp/los_windows

Optionally pass ``--assignments /path/to/split_assignments.csv`` with
``--study windows`` to reuse existing assignments. These must cover the exact
eligible cohort, match all three identifiers, and be patient-disjoint. Otherwise
the same seed-42 assignments are generated locally. No test scores are used to
choose the window or parameters.

.. list-table:: Recorded exploratory training-only CV, 82 stays / 61 patients
   :header-rows: 1

   * - Window
     - MAE (hours)
     - RMSE (hours)
   * - 6h
     - 60.81
     - 81.13
   * - 12h
     - 63.15
     - 86.02
   * - 24h
     - 63.80
     - 85.75
   * - Fitting-fold mean baseline
     - 58.61
     - 80.96

The 6h-minus-24h paired MAE difference is -2.98h, with a patient-bootstrap 95%
percentile interval [-7.84, 2.56]; the 12h-minus-24h difference is -0.65h
[-5.63, 4.56]. All paired MAE/RMSE intervals include zero. **No reliable 6-hour
advantage or equivalence is established.** All three models have higher observed
MAE and RMSE than the CV mean baseline. These are not the earlier test-set scores.
The 2,000 bootstrap replicates (seed 45) resample patients with all their stays,
holding trained models fixed; they do not capture full fitting/selection uncertainty.

Outputs, testing and limitations
--------------------------------

Outputs include aggregate JSON/CSV metrics, local split/fold assignments,
encoders, model checkpoints and patient-level predictions. Treat all generated
files as local artifacts: **never include clinical tables, real IDs, per-patient
predictions or checkpoints in a PR**. This contribution includes only source,
synthetic test generators and aggregate documentation.

.. code-block:: bash

    OMP_NUM_THREADS=1 python -m pytest -q -ra --durations=10 \
        tests/core/test_lightgbm_model.py \
        tests/core/test_lightgbm_icu_example.py \
        tests/core/test_lightgbm_icu_labels.py

Manual check: the synthetic command should emit ``synthetic: true``, a selected
configuration, three window metric rows and finite errors. The demo should
produce the counts above. Checkpoints and encoder metadata are local outputs;
use the same fitted processors when loading a checkpoint. ``Trainer.train`` is
intentionally rejected: fit tree models with ``model.fit``. This algorithm does
not use PyTorch backpropagation. Native training improvement, prediction parity,
finite losses, shapes and checkpoint equality are the relevant alternative checks;
this is not a claim of instructor approval for a rubric substitution.

Full MIMIC-IV is unvalidated. The 15-feature demo approximation differs from the
paper's larger feature set and protocol. Configuration selection already used
these training patients; subsequent window CV is exploratory. The paper reports
no matching 6/12/24-hour experiment, but broader novelty has not been established.
No UCA/DICA, delayed-feedback allocation extension, staffing benefit or GPU
performance is claimed. The entire clinical feature table is held in host memory;
the event CSV is streamed but selected observations are retained for aggregation.
