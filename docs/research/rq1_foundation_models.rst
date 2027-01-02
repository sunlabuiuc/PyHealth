RQ1: Are EHR foundation models better than specialized and feature-engineered models?
=====================================================================================

:Owner: John Wu (`@jhnwu3 <https://github.com/jhnwu3>`_)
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

- **Foundation models**: ``CLMBR`` (``pyhealth/models/clmbr.py``) and ``HFEHRFoundationModel`` (``pyhealth/models/ehr_fm.py``), frozen and finetuned; ``LLMEHREncoder`` (``pyhealth/models/llm_ehr_encoder.py``), a linear head on a frozen LLM, so frozen only.
- **Specialized models**: ``RNN_V2``, ``Transformer``, ``RETAIN``, ``StageNet``.
- **Feature-engineered models**: the configuration ``AutoImprover`` selects (``pyhealth/autoimprove``).

Datasets and tasks
------------------

YAIB tasks on MIMIC-III, MIMIC-IV and eICU (``pyhealth/tasks/yaib_*.py``); mortality, readmission and length of stay on MIMIC-IV, eICU and OMOP; the EHRSHOT tasks (``pyhealth/tasks/benchmark_ehrshot.py``).

Protocol
--------

``ModelBenchmark`` (``pyhealth/benchmarks/model.py``) with ``PatientSplit`` 0.8/0.1/0.1 and seeds 42, 1337 and 2024. AUROC and AUPRC with bootstrap CIs (``pyhealth/metrics/bootstrap.py``), ECE and Brier score, and paired win/loss tests between arms. Label efficiency at 1, 5, 10, 25 and 100% of training patients.

The task files are in ``leaderboard/model/rq1/``, and in
``leaderboard/model/yaib_mimic4_*.yaml`` for YAIB on MIMIC-IV. The README there
shows how to run them and which models can't run yet.

The paper
---------

- **Main table**: AUROC and AUPRC (95% CI) per task for the best model of each arm, with the winning arm marked where the paired difference is significant.
- **Main figure**: Gap between the best foundation model and the best specialized model, against the number of training labels.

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
   * - `BTY-77 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Main (step 1 of 3)
     - Foundation models and task views in ModelBenchmark
   * - `BTY-78 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Main (step 2 of 3)
     - Task grid YAMLs that run end to end
   * - `BTY-79 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Main (step 3 of 3)
     - Main analysis
   * - `BTY-80 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Autoimprove as a benchmark arm
   * - `BTY-81 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Label-efficiency protocol
   * - `BTY-82 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Foundation-model vocabulary coverage and embedding caching
   * - `BTY-83 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - MOTOR foundation model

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
``leaderboard/research/rq1/<dataset>/<task>/<model>/``, the exact command and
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

- ``pyhealth/benchmarks/model.py`` and ``leaderboard/model/run.py``
- ``EHRFoundationModelBase`` in ``pyhealth/models/ehr_fm.py`` and ``EHRFoundationModelTask``
- ``AutoImprover.evaluate_on_test`` in ``pyhealth/autoimprove/improver.py``
- the task views PR (#1590, not merged yet), which lets one task feed every arm
