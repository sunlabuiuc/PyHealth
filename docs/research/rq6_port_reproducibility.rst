RQ6: Do PyHealth's paper ports reproduce their papers?
======================================================

:Owner: to be assigned
:Target venue: set by the owner from the research terms (see :doc:`../research_initiative`)
:Status: open for claims

Question
--------

Run under one shared protocol, do the models ported into PyHealth through bounties reproduce the results their papers report, and do they beat simple baselines?

Hypothesis
----------

Many ports fall short of their reported numbers under a shared protocol, and a sizable share do not beat a well-tuned simple baseline on the paper's own task.

What is compared
----------------

- Each merged paper port, against its paper's reported number and a simple baseline (logistic regression or a GRU) on the same task.

Datasets and tasks
------------------

The dataset and task each paper used, where PyHealth loads it; public data first (PTB-XL, CPSC, PhysioNet 2019), credentialed data run by maintainers.

Protocol
--------

A per-port YAML records the paper's dataset, task, metric and reported value, with a citation; ``ModelBenchmark`` runs the port and the baseline with the same splits and seeds; the gap to the reported value and to the baseline is reported with bootstrap CIs, together with any documented deviation from the paper.

The paper
---------

- **Main table**: Reported vs. reproduced vs. baseline for every port, grouped by domain.
- **Main figure**: Reproduced minus reported metric per port, with CIs.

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
   * - `BTY-97 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Lead (first author)
     - Port YAML format, shared protocol and main analysis
   * - `BTY-98 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Sub-bounty (co-author)
     - EHR code-model ports
   * - `BTY-99 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Sub-bounty (co-author)
     - Drug-recommendation ports
   * - `BTY-100 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Sub-bounty (co-author)
     - Signal ports (ECG, EEG, sleep)
   * - `BTY-101 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Sub-bounty (co-author)
     - Imaging and multimodal ports

Claim a bounty by opening a pull request titled ``[BTY-<id>] ...``. A claim
lapses after 21 days with no activity on its pull request.

Results contract
----------------

Each pull request delivers code **and its own results**:

- the aggregate ``result.json`` files the benchmark writes (means and
  standard deviations over seeds; no per-patient outputs), under
  ``leaderboard/research/rq6/<dataset>/<task>/<model>/``;
- the exact command and the commit it ran on;
- tests on demo or synthetic data.

Run on any dataset you may use: public data, or credentialed data under your
own data use agreement. Maintainers rerun a subset to verify your results and
complete the grid on credentialed data. Never send credentialed data to a
third-party LLM API.

Builds on
---------

- the merged ports listed in ``bounty.yaml`` (completed bounties)
- the bounty audit rubric (provenance, fidelity, deviations)
- ``pyhealth/benchmarks/model.py``
