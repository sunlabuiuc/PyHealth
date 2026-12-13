RQ1: Are EHR foundation models better than specialized and feature-engineered models?
=====================================================================================

:Owner: to be assigned
:Target venue: set by the owner from the research terms (see :doc:`../research_initiative`)
:Status: open for claims

Question
--------

Across PyHealth's standardized EHR tasks and datasets, do EHR foundation models beat specialized models trained from scratch and feature-engineered models found by ``pyhealth.autoimprove``? On all tasks, none, or some, and if some, under which conditions?

Hypothesis
----------

Foundation models win when labels are scarce and the task resembles their pretraining data, and lose their edge on large, well-labeled ICU tasks and when their vocabulary covers few of the task's codes.

What is compared
----------------

- **Foundation models**: ``CLMBR``, ``HFEHRFoundationModel`` and ``LLMEHREncoder``, frozen and finetuned (``pyhealth/models/ehr_fm.py``).
- **Specialized models**: ``RNN_V2``, ``Transformer``, ``RETAIN``, ``StageNet``.
- **Feature-engineered models**: the configuration ``AutoImprover`` selects (``pyhealth/autoimprove``).

Datasets and tasks
------------------

YAIB tasks on MIMIC-III, MIMIC-IV and eICU (``pyhealth/tasks/yaib_*.py``); mortality, readmission and length of stay on MIMIC-IV, eICU and OMOP; the EHRSHOT tasks (``pyhealth/tasks/benchmark_ehrshot.py``).

Protocol
--------

``ModelBenchmark`` (``pyhealth/benchmarks/model.py``) with ``PatientSplit`` 0.8/0.1/0.1 and seeds 42, 1337 and 2024. AUROC and AUPRC with bootstrap CIs (``pyhealth/metrics/bootstrap.py``), ECE and Brier score, and paired win/loss tests between arms. Label efficiency at 1, 5, 10, 25 and 100% of training patients.

The paper
---------

- **Main table**: AUROC and AUPRC (95% CI) per task for the best model of each arm, with the winning arm marked where the paired difference is significant.
- **Main figure**: Gap between the best foundation model and the best specialized model, against the number of training labels.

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
   * - `BTY-77 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Lead (first author)
     - Benchmark harness, task grid and main analysis
   * - `BTY-78 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Sub-bounty (co-author)
     - autoimprove as a benchmark arm
   * - `BTY-79 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Sub-bounty (co-author)
     - Label-efficiency protocol
   * - `BTY-80 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Sub-bounty (co-author)
     - Vocabulary coverage and embedding caching
   * - `BTY-81 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Sub-bounty (co-author)
     - MOTOR foundation model

Claim a bounty by opening a pull request titled ``[BTY-<id>] ...``. A claim
lapses after 21 days with no activity on its pull request.

Results contract
----------------

Each pull request delivers code **and its own results**:

- the aggregate ``result.json`` files the benchmark writes (means and
  standard deviations over seeds; no per-patient outputs), under
  ``leaderboard/research/rq1/<dataset>/<task>/<model>/``;
- the exact command and the commit it ran on;
- tests on demo or synthetic data.

Run on any dataset you may use: public data, or credentialed data under your
own data use agreement. Maintainers rerun a subset to verify your results and
complete the grid on credentialed data. Never send credentialed data to a
third-party LLM API.

Builds on
---------

- ``pyhealth/benchmarks/model.py`` and ``leaderboard/model/run.py``
- ``EHRFoundationModelBase`` in ``pyhealth/models/ehr_fm.py`` and ``EHRFoundationModelTask``
- ``AutoImprover.evaluate_on_test`` in ``pyhealth/autoimprove/improver.py``
- the task views PR (#1590), which lets one task feed every arm
