RQ5: Are benchmark gains real, or shortcuts?
============================================

:Owner: to be assigned
:Target venue: set by the owner from the research terms (see :doc:`../research_initiative`)
:Status: open for claims

Question
--------

How much of each PyHealth task can trivial baselines solve, which tasks leak information or carry label errors, and which reported gains come from shortcuts?

Hypothesis
----------

On several tasks a trivial baseline (sequence length, visit count, demographics) comes within a few AUROC points of the best model, and some tasks have leakage or label errors that inflate scores.

What is compared
----------------

- **Trivial baselines**: sequence length, number of visits or codes, time since admission, demographics-only logistic regression.
- **The best leaderboard model** per task.

Datasets and tasks
------------------

Every task the leaderboard uses, starting with YAIB and PhysioNet 2019 sepsis (public).

Protocol
--------

Trivial baselines run as ``ModelBenchmark`` models under the same splits and seeds; paired bootstrap of the gap to the best model; automated checks for features recorded after the prediction time, patients shared across splits and processors fit on non-training data; label audits against task definitions on demo data.

The paper
---------

- **Main table**: Best model vs. best trivial baseline per task (AUROC, 95% CI), with flagged tasks.
- **Main figure**: Share of each task's headroom above chance that the trivial baseline already captures.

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
   * - `BTY-94 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Lead (first author)
     - Trivial-baseline suite and main analysis
   * - `BTY-95 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Sub-bounty (co-author)
     - Leakage checks for tasks and splits
   * - `BTY-96 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Sub-bounty (co-author)
     - Label audits

Claim a bounty by opening a pull request titled ``[BTY-<id>] ...``. A claim
lapses after 21 days with no activity on its pull request.

Results contract
----------------

Each pull request delivers code **and its own results**:

- the aggregate ``result.json`` files the benchmark writes (means and
  standard deviations over seeds; no per-patient outputs), under
  ``leaderboard/research/rq5/<dataset>/<task>/<model>/``;
- the exact command and the commit it ran on;
- tests on demo or synthetic data.

Run on any dataset you may use: public data, or credentialed data under your
own data use agreement. Maintainers rerun a subset to verify your results and
complete the grid on credentialed data. Never send credentialed data to a
third-party LLM API.

Builds on
---------

- the length-only baseline in ``examples/joint_seq_image_physionet2019_sepsis.py``
- ``pyhealth/benchmarks/model.py``
- ``paired_bootstrap_diff`` in ``pyhealth/metrics/bootstrap.py``
