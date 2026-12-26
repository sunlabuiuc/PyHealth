RQ5: Do PyHealth's paper ports reproduce their papers?
======================================================

:Owner: John Wu (`@jhnwu3 <https://github.com/jhnwu3>`_)
:Target venue: set by the owner from the research terms (see :doc:`../research_initiative`)
:Status: open for claims
:Implementation: :doc:`Reproduction workflow and API <../api/reproductions>`

Question
--------

Run under one shared protocol, do the models ported into PyHealth through bounties reproduce the results their papers report, and do they beat simple baselines? This checks our bounty process, not the people who built the ports: everyone whose port is studied is invited as a co-author.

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
   * - `BTY-104 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Main (step 1 of 2)
     - Shared reproduction protocol
   * - `BTY-105 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Main (step 2 of 2)
     - Main analysis
   * - `BTY-106 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Reproduce EHR code-model ports
   * - `BTY-107 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Reproduce drug-recommendation ports
   * - `BTY-108 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Reproduce signal ports
   * - `BTY-109 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Reproduce imaging and multimodal ports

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
``leaderboard/research/rq5/<dataset>/<task>/<model>/``, the exact command and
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

- the merged ports listed in ``bounty.yaml`` (completed bounties)
- the bounty audit rubric (provenance, fidelity, deviations)
- ``pyhealth/benchmarks/model.py``
