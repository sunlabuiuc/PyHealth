RQ3: Do clinical models hold up across hospitals, time and datasets?
====================================================================

:Owner: to be assigned
:Target venue: set by the owner from the research terms (see :doc:`../research_initiative`)
:Status: open for claims

Question
--------

How much do specialized models, foundation models and feature-engineered models lose under site, temporal and dataset shift? Does their calibration survive, and do conformal prediction sets keep their coverage?

Hypothesis
----------

All model families lose discrimination under shift, calibration degrades more than AUROC, and a small labeled sample from the new site recovers most of the calibration loss.

What is compared
----------------

- The same three model families as RQ1, trained on a source population and tested on a target population.
- Post-hoc calibration and conformal methods from ``pyhealth/calib``.

Datasets and tasks
------------------

PhysioNet 2019 sepsis, hospital A to B (public; ``pyhealth/tasks/physionet2019_sepsis.py``); eICU by ``hospitalid``; MIMIC-IV by ``anchor_year_group`` (temporal); MIMIC-IV to eICU and back on the shared YAIB tasks.

Protocol
--------

Shift protocols in ``pyhealth.benchmarks``: processors fit on source training data only; in-distribution and shifted test sets scored with the same metrics (AUROC, AUPRC, ECE, Brier, bootstrap CIs); conformal coverage gap and set size; recalibration curves against the number of target-site labels.

The paper
---------

- **Main table**: In-distribution vs. shifted AUROC, AUPRC and ECE per model family and shift.
- **Main figure**: Conformal coverage gap under each shift, and ECE against the number of target-site labels used for recalibration.

Every number in the paper comes from code merged into PyHealth, so the paper
and its benchmark ship together.

Bounties
--------

.. list-table::
   :widths: 15 25 60
   :header-rows: 1

   * - Bounty
     - Role
     - Work
   * - `BTY-86 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Lead (first author)
     - Shift protocols and main analysis
   * - `BTY-87 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Sub-bounty (co-author)
     - Conformal coverage under shift
   * - `BTY-88 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Sub-bounty (co-author)
     - Recalibration on a new site
   * - `BTY-89 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Sub-bounty (co-author)
     - Cross-dataset transfer on YAIB

Claim a bounty by opening a pull request titled ``[BTY-<id>] ...``. A claim
lapses after 21 days with no activity on its pull request.

Results contract
----------------

Each pull request delivers code **and its own results**:

- the aggregate ``result.json`` files the benchmark writes (means and
  standard deviations over seeds; no per-patient outputs), under
  ``leaderboard/research/rq3/<dataset>/<task>/<model>/``;
- the exact command and the commit it ran on;
- tests on demo or synthetic data.

Run on any dataset you may use: public data, or credentialed data under your
own data use agreement. Maintainers rerun a subset to verify your results and
complete the grid on credentialed data. Never send credentialed data to a
third-party LLM API.

Builds on
---------

- the hospital split in ``examples/joint_seq_image_physionet2019_sepsis.py``
- ``examples/conformal_eeg/*_covariate_shift_conformal.py`` and ``examples/label_shift_conformal.py``
- ``examples/logistic_recalibration_new_site.py``
- ``pyhealth/tasks/yaib_mimic4.py`` and ``pyhealth/tasks/yaib_eicu.py``
