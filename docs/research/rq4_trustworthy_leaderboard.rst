RQ4: Do leaderboard rankings survive uncertainty, calibration, fairness and robustness?
=======================================================================================

:Owner: to be assigned
:Target venue: set by the owner from the research terms (see :doc:`../research_initiative`)
:Status: open for claims

Question
--------

When a leaderboard reports more than mean AUROC (confidence intervals, calibration, subgroup performance and robustness to missing history), do model rankings change?

Hypothesis
----------

Many top-ranked differences are within noise, and rankings by calibration, worst-subgroup performance and robustness disagree with the AUROC ranking.

What is compared
----------------

- Every model on the PyHealth leaderboard (``leaderboard/model``), plus the RQ1 arms as they land.

Datasets and tasks
------------------

The leaderboard tasks: YAIB on MIMIC-IV, extended to MIMIC-III and eICU, and the RQ1 task grid.

Protocol
--------

``ModelBenchmark`` result.json extended with bootstrap CIs, ECE and Brier score, subgroup metrics (``pyhealth/metrics/group_fairness.py``) by age group, sex and, where recorded, race and ethnicity, and performance with 10 to 50% of each patient's history removed. Rank stability: Kendall tau between the AUROC ranking and each other criterion, and the share of pairwise gaps that are significant.

The paper
---------

- **Main table**: Share of pairwise model gaps that are significant, and Kendall tau between rankings, per task.
- **Main figure**: Model ranks under each criterion (a bump chart per task).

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
   * - `BTY-90 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Lead (first author)
     - Extended result.json and rank-stability analysis
   * - `BTY-91 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Sub-bounty (co-author)
     - Subgroup attributes for every leaderboard dataset
   * - `BTY-92 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Sub-bounty (co-author)
     - Robustness protocol for every leaderboard task
   * - `BTY-93 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Sub-bounty (co-author)
     - New criteria on the leaderboard

Claim a bounty by opening a pull request titled ``[BTY-<id>] ...``. A claim
lapses after 21 days with no activity on its pull request.

Results contract
----------------

Each pull request delivers code **and its own results**:

- the aggregate ``result.json`` files the benchmark writes (means and
  standard deviations over seeds; no per-patient outputs), under
  ``leaderboard/research/rq4/<dataset>/<task>/<model>/``;
- the exact command and the commit it ran on;
- tests on demo or synthetic data.

Run on any dataset you may use: public data, or credentialed data under your
own data use agreement. Maintainers rerun a subset to verify your results and
complete the grid on credentialed data. Never send credentialed data to a
third-party LLM API.

Builds on
---------

- ``pyhealth/metrics/bootstrap.py``, ``calibration.py``, ``group_fairness.py`` and ``clinical.py``
- ``masked_history_batches`` in ``pyhealth/benchmarks/robustness.py``
- ``examples/calibration_and_bootstrap_ci.py``
- ``leaderboard/model/leaderboard.yaml``
