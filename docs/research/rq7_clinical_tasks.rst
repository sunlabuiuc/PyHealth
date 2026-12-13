RQ7: How best to predict it? Clinical prediction tasks from practice
====================================================================

:Owner: John Wu (`@jhnwu3 <https://github.com/jhnwu3>`_)
:Target venue: set by the owner from the research terms (see :doc:`../research_initiative`)
:Status: open for claims

Question
--------

Clinicians bring us concrete prediction problems: diabetic ketoacidosis, catheter-associated urinary tract infection, in-hospital cardiac arrest and unplanned intubation, asthma exacerbations, antibiotic susceptibility and retinopathy of prematurity. For each, how best do we predict it: which inputs, prediction windows and model families work, how well, and how much does a careful task definition matter?

Hypothesis
----------

Most of the achievable performance comes from the task definition (cohort, index time, windows and label) rather than the model family; deep and foundation models help most on tasks with long histories and notes, and simple models stay competitive on short-window tasks.

What is compared
----------------

- The RQ1 model families: logistic regression and gradient boosting, RNN, Transformer and StageNet, and an EHR foundation model.
- For DKA, a high-sensitivity screening model against a high-precision confirmatory model, and the two combined.
- For retinopathy of prematurity, image models trained on one dataset and tested on another.

Datasets and tasks
------------------

MIMIC-IV (hospital, ICU, ED and note modules) for DKA, CAUTI, cardiac arrest, unplanned intubation, asthma exacerbations and antibiotic susceptibility (``microbiologyevents``); public retinopathy of prematurity fundus datasets (for example FARFUM-RoP, and Timkovič et al., Scientific Data 2024).

Protocol
--------

One task pattern for every event: index time, observation window, prediction window, patients with the event before the index time excluded, patient-level splits and seeds 42, 1337 and 2024, with leakage tests. AUROC and AUPRC with bootstrap CIs, calibration, and sensitivity at fixed alert rates (``alert_rate_metrics``). Each task documents its label definition and how it differs from the clinical or surveillance definition.

The paper
---------

- **Main table**: AUROC, AUPRC and sensitivity at a fixed alert rate per task and model family, with the best model per task marked.
- **Main figure**: Performance against prediction window for each task, by model family.

Every number in the paper comes from code merged into PyHealth, so the paper
and its benchmark ship together.

Bounties
--------

The **main bounties** build the paper's core, in order, a few weeks each.
The **smaller bounties** add protocols, metrics, models and results, and can be
done in any order.

.. list-table::
   :widths: 14 26 60
   :header-rows: 1

   * - Bounty
     - Role
     - Work
   * - `BTY-116 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Main (step 1 of 2)
     - Shared protocol for prediction-window tasks
   * - `BTY-117 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Main (step 2 of 2)
     - Results across model families and main analysis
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

- ``DKAPredictionMIMIC4`` in ``pyhealth/tasks/dka.py``
- ``EDDispositionMIMIC4`` in ``pyhealth/tasks/ed_disposition_mimic4.py`` (MIMIC-IV ED)
- ``pyhealth/benchmarks/model.py`` and ``alert_rate_metrics`` in ``pyhealth/metrics/clinical.py``
- image dataset classes such as ``HAM10000Dataset`` (``pyhealth/datasets/ham10000.py``)
