RQ4: Can we trust benchmark rankings?
=====================================

:Owner: John Wu (`@jhnwu3 <https://github.com/jhnwu3>`_)
:Target venue: set by the owner from the research terms (see :doc:`../research_initiative`)
:Status: open for claims

Question
--------

Do model rankings hold up once results carry confidence intervals, calibration, subgroup and robustness checks? And how much of each task do trivial baselines already solve, or do leakage and label errors explain?

Hypothesis
----------

Many top-ranked differences are within noise, and rankings by calibration, worst-subgroup performance and robustness disagree with the AUROC ranking. On several tasks a trivial baseline (sequence length, visit count, demographics) comes within a few AUROC points of the best model, and some tasks have leakage or label errors that inflate scores.

What is compared
----------------

- Every model on the PyHealth leaderboard (``leaderboard/model``), plus the RQ1 arms as they land.
- **Trivial baselines**: sequence length, number of visits or codes, time since admission, demographics-only logistic regression.

Datasets and tasks
------------------

The leaderboard tasks: YAIB on MIMIC-IV, extended to MIMIC-III and eICU, plus PhysioNet 2019 sepsis (public).

Protocol
--------

``ModelBenchmark`` result.json extended with bootstrap CIs, ECE and Brier score, subgroup metrics (``pyhealth/metrics/group_fairness.py``) by age group, sex and, where recorded, race and ethnicity, and performance with 10 to 50% of each patient's history removed. Rank stability: Kendall tau between the AUROC ranking and each other criterion, and the share of pairwise gaps that are significant. Trivial baselines run as ``ModelBenchmark`` models under the same splits and seeds; automated leakage checks and label audits on demo data.

The paper
---------

- **Main table**: Share of pairwise model gaps that are significant, Kendall tau between rankings by each criterion, and best model vs. best trivial baseline per task.
- **Main figure**: Model ranks under each criterion, and the share of each task's headroom that a trivial baseline already captures.

Every number in the paper comes from code merged into PyHealth, so the paper
and its benchmark ship together.

Bounties
--------

The **lead track** is the critical path to the paper, split into steps of a
few weeks each. **Sub-bounties** add protocols, metrics, models and results.

.. list-table::
   :widths: 14 26 60
   :header-rows: 1

   * - Bounty
     - Role
     - Work
   * - `BTY-96 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Lead track (step 1 of 3)
     - Uncertainty and calibration in result.json
   * - `BTY-97 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Lead track (step 2 of 3)
     - Trivial-baseline suite
   * - `BTY-98 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Lead track (step 3 of 3)
     - Main analysis
   * - `BTY-99 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Sub-bounty
     - Subgroup attributes for every leaderboard dataset
   * - `BTY-100 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Sub-bounty
     - Robustness to missing history
   * - `BTY-101 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Sub-bounty
     - Leakage checks
   * - `BTY-102 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Sub-bounty
     - Label audits
   * - `BTY-103 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Sub-bounty
     - New criteria on the leaderboard

Claim a bounty by opening a pull request titled ``[BTY-<id>] ...``; teams can
claim one together. A claim lapses after 21 days with no activity on its pull
request.

Completing a bounty
-------------------

A bounty is complete when its pull request merges **and** you present the
work to the RQ owner (a short call or a recorded walkthrough with slides):

- what you built and how it fits the RQ's protocol;
- how to run it, from a clean checkout, with one command;
- your results, and how they compare to what the card expects;
- what is left, and anything that surprised you.

Each pull request also delivers the aggregate ``result.json`` files the
benchmark writes (no per-patient outputs) under
``leaderboard/research/rq4/<dataset>/<task>/<model>/``, the exact command and
commit, and tests on demo or synthetic data.

Authorship
----------

See :doc:`../research_initiative` for the full rules. In short: the RQ owner
decides authorship on the quality of the work. Whoever delivers the lead
track's critical path and stays through writing is first author; sub-bounties,
merged lead steps and partial work earn co-authorship. Running the full
experiments on your own compute or credentialed data puts your results
straight into the paper and counts toward author order.

Builds on
---------

- ``pyhealth/metrics/bootstrap.py``, ``calibration.py``, ``group_fairness.py`` and ``clinical.py``
- ``masked_history_batches`` in ``pyhealth/benchmarks/robustness.py``
- ``examples/calibration_and_bootstrap_ci.py``
- ``leaderboard/model/leaderboard.yaml``
- the length-only baseline in ``examples/joint_seq_image_physionet2019_sepsis.py``
