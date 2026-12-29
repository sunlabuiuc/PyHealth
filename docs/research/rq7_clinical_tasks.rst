RQ7: Do existing clinical benchmark tasks translate to newer ones?
==================================================================

:Owner: John Wu (`@jhnwu3 <https://github.com/jhnwu3>`_)
:Target venue: set by the owner from the research terms (see :doc:`../research_initiative`)
:Status: open for claims

Question
--------

Model comparisons in clinical machine learning mostly come from a handful of benchmark tasks: in-hospital mortality, readmission, length of stay and the YAIB tasks. Do their conclusions (which model family wins, how much history and data matter, how well calibrated models are) carry over to newer, clinically relevant tasks that clinicians bring us: diabetic ketoacidosis, catheter-associated urinary tract infection, in-hospital cardiac arrest and unplanned intubation, asthma exacerbations, antibiotic susceptibility and retinopathy of prematurity? And how best do we predict each?

Hypothesis
----------

Model rankings on the standard tasks only partly transfer. They agree on long-history EHR tasks but not on short-window event prediction, where the task definition (cohort, index time, windows and label) matters more than the model family.

What is compared
----------------

- **Model families** (as in RQ1): logistic regression and gradient boosting, RNN, Transformer and StageNet, and an EHR foundation model, each fed its own task view.
- **Existing benchmark tasks**: YAIB on MIMIC-IV, and MIMIC-IV in-hospital mortality and readmission.
- **New clinical tasks**: the smaller bounties below, each a revamped PyHealth task; for DKA, also a high-sensitivity screening model against a high-precision confirmatory model.

Datasets and tasks
------------------

MIMIC-IV (hospital, ICU, ED and note modules) for the existing tasks and for DKA, CAUTI, cardiac arrest, unplanned intubation, asthma exacerbations and antibiotic susceptibility (``microbiologyevents``); public retinopathy of prematurity fundus datasets (for example FARFUM-RoP, and Timkovič et al., Scientific Data 2024).

Protocol
--------

Every new task is a revamped PyHealth task built on task views (#1590): one task definition with a view per model family (code sequences, dense time series, notes or images), on one prediction-window pattern (index time, observation and prediction windows, patients with the event before the index time excluded), with leakage tests. Existing and new tasks form one benchmark suite in ``pyhealth.benchmarks`` with patient-level splits and seeds 42, 1337 and 2024. Metrics: AUROC and AUPRC with bootstrap CIs, calibration, and sensitivity at fixed alert rates (``alert_rate_metrics``). Translation: Kendall tau between the model-family ranking on the existing tasks and on each new task, with bootstrap CIs. Each task documents its label definition and how it differs from the clinical or surveillance definition.

The paper
---------

- **Main table**: AUROC, AUPRC and sensitivity at a fixed alert rate per model family on existing and new tasks, and Kendall tau between the rankings.
- **Main figure**: Each model family's rank on the existing tasks against its rank on each new task.

``examples/clinical_tasks/rq7_benchmark.py`` runs the unified
``RQ7BenchmarkSuite`` (using the configs in ``leaderboard/model/rq7/`` or
``--synthetic`` for offline verification) to write the ``result.json`` files.
``examples/clinical_tasks/rq7_report.py`` builds both from the saved
``result.json`` files; see *RQ7 Benchmark Suite* and *RQ7 Translation Analysis*
in :doc:`../api/benchmarks` for the commands, for how seeds, tasks and model
families are combined, and for ``TranslationBenchmark``, which saves what the
confidence intervals need.

Every number in the paper comes from code merged into PyHealth, so the paper
and its benchmark ship together.

Bounties
--------

The **main bounties** build the paper's core, in order, a few weeks each.
The **smaller bounties** add protocols, metrics, models and results, and can be
done in any order.
Each bounty id links to the `bounty board <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
(issue #1489), which lists every open bounty and who has claimed it.

.. list-table::
   :widths: 14 26 60
   :header-rows: 1

   * - Bounty
     - Role
     - Work
   * - `BTY-116 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Main (step 1 of 3)
     - New clinical tasks on task views
   * - `BTY-117 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Main (step 2 of 3)
     - Benchmark suite and results
   * - `BTY-124 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Main (step 3 of 3)
     - Translation analysis
   * - `BTY-118 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Diabetic ketoacidosis: early prediction and staged screening
   * - `BTY-119 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Catheter-associated urinary tract infection
   * - `BTY-120 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - In-hospital cardiac arrest and unplanned intubation
   * - `BTY-121 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Asthma exacerbations
   * - `BTY-122 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Antibiotic susceptibility from the EHR
   * - `BTY-123 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Retinopathy of prematurity from fundus images

Claim a bounty by opening a pull request titled ``[BTY-<id>] ...``; teams can
claim one together. A claim lapses after 21 days with no activity on its pull
request.

Completing a bounty
-------------------

A bounty is complete when its pull request merges **and** you post a short
write-up on the `PyHealth Discord <https://discord.gg/mpb835EHaX>`_, tagging the question's owner. No
slides or call needed; a few paragraphs, or a short screen recording if you
prefer, covering:

- what you built and how it fits this question's protocol;
- how to run it from a clean checkout, with one command;
- your results, and how they compare to what this card expects;
- what is left, and anything that surprised you.

The owner replies there with questions or a sign-off. Discord is also where
to ask questions, find teammates and check in while you work.

Each pull request also delivers the aggregate ``result.json`` files the
benchmark writes (no per-patient outputs) under
``leaderboard/research/rq7/<dataset>/<task>/<model>/``, the exact command and
commit, and tests on demo or synthetic data.

Authorship
----------

See :doc:`../research_initiative` for the full rules. In short: the question's
owner decides authorship on the quality of the work. Whoever finishes the main
bounties and helps write the paper is first author; smaller bounties, merged
main steps and partial work earn co-authorship. Running the full
experiments on your own compute or credentialed data puts your results
straight into the paper and counts toward author order.

Builds on
---------

- the task views PR (#1590, not merged yet), which lets one task definition feed every model family
- ``DKAPredictionMIMIC4`` in ``pyhealth/tasks/dka.py``, the first task to revamp
- the YAIB tasks (``pyhealth/tasks/yaib_mimic4.py``) and ``EDDispositionMIMIC4`` (MIMIC-IV ED)
- ``pyhealth/benchmarks/model.py``, ``leaderboard/model/run.py`` and ``alert_rate_metrics`` in ``pyhealth/metrics/clinical.py``
- image dataset classes such as ``HAM10000Dataset`` (``pyhealth/datasets/ham10000.py``)
