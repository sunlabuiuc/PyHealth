PyHealth Research Initiative
============================

Overview
--------

The PyHealth Research Initiative (PHRI) is an open research program that answers real questions about
how well healthcare AI works, and builds the answers into PyHealth. Every project is a **research
question (RQ)** that is planned as one paper before anyone writes code: the question, the hypothesis,
the datasets, tasks and models compared, the protocol, and the paper's main table and figure. The work
is split into **research bounties** that anyone can claim, and all of it is built in
``pyhealth.benchmarks``, so the code behind the paper is already in PyHealth when the paper is written.

Our goals are:

1. **Better, more accessible evaluations**: benchmarks that anyone can rerun, on public data where possible
2. **Real answers**: questions whose answer changes how people build or deploy clinical models
3. **Papers that ship with their code**: no separate, unmerged research code at the end of a project

How It Works
------------

1. **Pick a research question.** Each RQ has a card under :doc:`research/index` with its plan, its
   owner and its bounties.
2. **Claim a bounty.** Open a pull request titled ``[BTY-<id>] ...`` (a draft is fine). The
   `bounty board <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_ shows what is claimed.
3. **Build, share results and post a write-up.** Your pull request delivers the code and your own
   results (see the results contract below). When it merges, post a short write-up on the
   `PyHealth Discord <https://discord.gg/mpb835EHaX>`_ and tag the RQ owner: what you built, how to run it, your results
   and what is left. No slides needed.
4. **Write the paper.** When the main bounties and enough smaller ones are merged, maintainers complete
   the experiment grid and the authors write the paper together, aimed at the next research term.

Authorship
~~~~~~~~~~

Authorship is the main reward, and we are generous with it: see the papers below, whose authors
include contributors from this program. It is decided by the RQ owner on the quality of the work.
We can promise authorship for good work, not acceptance at a venue.

- **Main bounties**: the core of the paper, done in order, a few weeks each. Whoever finishes
  them **and helps write the paper** is **first author**. If that person leaves after their steps
  merge, they stay on the paper as a co-author (co-first when they did most of the main bounties),
  and the owner or another contributor leads the writing.
- **Smaller bounties**: protocols, metrics, models and result batches. Completing one earns
  **co-authorship**.
- **Partial work counts.** A merged step or a partly delivered bounty is credited, and so is work
  picked up after someone else's claim lapsed.
- **Work together.** Several people can claim one bounty as a team (list everyone in the pull
  request); the credit is shared.
- **Your own compute counts.** Running the full experiments on your own compute or credentialed
  data puts your results straight into the paper and counts toward author order. Without it,
  maintainers run them; that is a known limitation.
- **RQ owner**: the maintainer who defined the RQ, reviews its pull requests, carries the paper to
  submission and is its senior author. Each paper has a contribution statement saying who did what.

Expectations
~~~~~~~~~~~~

- **You don't need to stay for a whole research cycle.** Each bounty takes a few weeks,
  and merged work keeps its credit. Staying through writing is what earns first authorship.
- **Claims lapse after 21 days** with no activity on the pull request (commits, comments or edits),
  so stalled work is freed for others. Any update renews the claim, and a lapsed bounty can be
  claimed again.
- **Results contract.** Each pull request delivers the harness's aggregate ``result.json`` files
  (means and standard deviations over seeds, no per-patient outputs) under
  ``leaderboard/research/rq<N>/``, the exact command and commit, and tests on demo or synthetic
  data. Run on any data you may use, public or credentialed under your own data use agreement.
  Maintainers rerun a subset to verify and complete the grid on credentialed data.
- **Write-up on Discord.** A bounty is complete when its pull request merges and you have posted a
  short write-up on the `PyHealth Discord <https://discord.gg/mpb835EHaX>`_, tagging the RQ owner: what you built, how to
  run it with one command, your results, and what is left. No slides or call needed. The owner
  replies there with questions or a sign-off.
- **Data use.** Never send credentialed data (MIMIC, eICU and other PhysioNet datasets) to a
  third-party LLM API. Use an approved service or a local model, and stubs in tests.
- **Review.** Research pull requests are reviewed against their RQ's protocol (see
  :doc:`how_to_contribute`): a documented protocol, runnable experiments, the same splits and seeds
  for every method, and no leakage.

Open Research Questions
-----------------------

All seven are owned by John Wu for now.

.. list-table::
   :widths: 8 56 18 18
   :header-rows: 1
   :class: research-table

   * - RQ
     - Question
     - Main bounties
     - Smaller bounties
   * - 1
     - :doc:`Are EHR foundation models better than specialized and feature-engineered models? <research/rq1_foundation_models>`
     - BTY-77 to 79
     - BTY-80 to 83
   * - 2
     - :doc:`Can an LLM with coding tools out-interpret existing feature-attribution methods? <research/rq2_llm_interpreters>`
     - BTY-84 to 86
     - BTY-87 to 89
   * - 3
     - :doc:`Do clinical models hold up across hospitals, time and datasets? <research/rq3_shift_transfer>`
     - BTY-90 to 92
     - BTY-93 to 95
   * - 4
     - :doc:`Can we trust benchmark rankings? <research/rq4_trustworthy_benchmarks>`
     - BTY-96 to 98
     - BTY-99 to 103
   * - 5
     - :doc:`Do PyHealth's paper ports reproduce their papers? <research/rq5_port_reproducibility>`
     - BTY-104 to 105
     - BTY-106 to 109
   * - 6
     - :doc:`Do learned models beat the clinical scores clinicians already use? <research/rq6_clinical_scores>`
     - BTY-110 to 111
     - BTY-112 to 115
   * - 7
     - :doc:`Do existing clinical benchmark tasks translate to newer ones? <research/rq7_clinical_tasks>`
     - BTY-116, 117 and 124
     - BTY-118 to 123

Have a question that fits ``pyhealth.benchmarks``? Propose it on
`Discord <https://discord.gg/mpb835EHaX>`_ as an RQ card: question, hypothesis, protocol and the
paper's main table.

Who Can Join
------------

Anyone. We don't care about your title or institution; we ask that you write decent-quality code and
are self-driven. You apply by doing research with us: your first research bounty is your application.

- **Join the** `PyHealth Discord <https://discord.gg/mpb835EHaX>`_ **first** and introduce yourself. It is where questions,
  check-ins, team-ups and bounty write-ups happen, and how we know who you are.
- **You are officially a member** once your first research bounty (any main or smaller one) is
  complete: post your merged pull request on Discord and tag a maintainer, and you get the Research
  Initiative role.

- **Past bounty contributors are already qualified.** If you have completed a bounty of either kind,
  you are welcome in PHRI; pick an RQ and claim a bounty.
- **Two kinds of bounties.** *Research bounties* (category ``research``) are PHRI and earn
  authorship for good work. *Contribution bounties* (paper ports, datasets, tasks) are credited on
  `pyhealth.dev <https://pyhealth.dev/bounties.html>`_ and in the DL4H course, without an authorship
  promise; they remain a good way to learn the codebase.
- **Industry collaboration.** If you are interested in working with our industry partners, also fill
  in the `application form <https://docs.google.com/forms/d/e/1FAIpQLSc96iNxjnQPaCWc8ml8eEsxFgZlIQI6XxkNslM9A8G9LILe_Q/viewform?usp=publish-editor>`_.

**Format**: remote. Code goes through pull requests; everything else (questions, check-ins,
write-ups, sign-offs) happens on the `PyHealth Discord <https://discord.gg/mpb835EHaX>`_. **Time commitment**: whatever a bounty needs;
claims lapse after 21 days without activity.

Research Terms
--------------

Papers are aimed at the conference cycles below. Each RQ's owner picks the term its paper targets.

.. list-table:: Upcoming Research Terms
   :widths: 20 25 30 25
   :header-rows: 1
   :class: research-table

   * - Term
     - Period
     - Target Conference
     - Est. Submission Deadline
   * - Fall Term
     - Sep – Dec 2026
     - `CHIL 2027 <https://chilconference.org>`_
     - ~Feb 2027
   * - Spring Term
     - Jan – Apr 2027
     - `MLHC 2027 <https://www.mlforhc.org>`_
     - ~May 2027
   * - Summer Term
     - Apr – Aug 2027
     - `ML4H 2027 <https://ml4h.cc>`_
     - ~Sep 2027

Research Contributions
----------------------

Papers from PyHealth Research Initiative participants:

.. list-table:: PyHealth Research Initiative Papers
   :widths: 10 25 35 15 15
   :header-rows: 1
   :class: research-table

   * - Year
     - Researcher(s)
     - Paper Title
     - Venue
     - Links
   * - 2026
     - Jalen Jiang, Chufan Gao, Ethan Rasmussen, Stephen Z. Xie, Jimeng Sun
     - Accelerating Reproducible Research in Synthetic EHR Generation
     - arXiv
     - `Paper <https://arxiv.org/abs/2606.06990>`_
   * - 2026
     - Arjun Chatterjee, Sayeed Sajjad Razin
     - Making Conformal Predictors Robust in Healthcare Settings: a Case Study on EEG Classification
     - AIME 2026
     - `Paper <https://arxiv.org/abs/2602.19483>`_
   * - 2026
     - Gabriel Jason Lee, Jathurshan Pradeepkumar, Jimeng Sun
     - Test-Time Adaptation for EEG Foundation Models: A Systematic Study under Real-World Distribution Shifts
     - MLHC 2026
     - `Paper <https://arxiv.org/abs/2604.16926>`_
   * - 2026
     - Yongda Fan, John Wu, Andrea Fitzpatrick, Naveen Baskaran, Jimeng Sun, Adam Cross
     - A Practical Guide Towards Interpreting Time-Series Deep Clinical Predictive Models: A Reproducibility Study
     - arXiv
     - `Paper <https://arxiv.org/html/2603.24828v1>`_
   * - 2025
     - Zilal Eiz Al Din
     - MIMIC-RD: Can LLMs differentially diagnose rare diseases in real-world clinical settings?
     - ML4H 2025
     - `Paper <https://openreview.net/forum?id=CrZyNUfWHp>`_
   * - 2025
     - Abraham Francisco Arellano Tavara, Umesh Kumar
     - Prostate-VarBench: A Benchmark with Interpretable TabNet Framework for Prostate Cancer Variant Classification
     - ML4H 2025
     - `Paper <https://openreview.net/forum?id=zOUjZgKD2E>`_
   * - 2025
     - Sharim Khan
     - Social Determinants of Health Prediction for ICD-9 Code with Reasoning Models
     - ML4H 2025
     - `Paper <https://openreview.net/forum?id=gMpzlCnq66>`_

What You'll Gain
----------------

1. **Authorship**: on a paper planned from day one, decided by the RQ owner on the quality of your work
2. **Merged, cited code**: your benchmark lives in PyHealth, where others use and cite it
3. **Review from the RQ owner**: regular check-ins and code review from the maintainer who owns the question
4. **Real answers**: work on questions that change how clinical AI is evaluated
5. **Collaborations**: potential industry and academic collaborations

Stay Connected
--------------

For more information about the PyHealth Research Initiative:

**Best way to reach us:** Join our `Discord server <https://discord.gg/mpb835EHaX>`_ — Join the community, ask questions, 
share what you're working on, and get the fastest response from the team!

Additional resources:

- **GitHub**: `https://github.com/sunlabuiuc/PyHealth <https://github.com/sunlabuiuc/PyHealth>`_ — Star the repo, open issues, submit PRs
- **Documentation**: https://pyhealth.readthedocs.io
- **Mailing List**: `Subscribe here <https://docs.google.com/forms/d/e/1FAIpQLSfpJB5tdkI7BccTCReoszV9cyyX2rF99SgznzwlOepi5v-xLw/viewform?usp=header>`_ — Get updates delivered to your inbox
- **Email**: johnwu3@illinois.edu

Acknowledgments
---------------

The PyHealth Research Initiative is made possible through the support of:

- SunLab at the University of Illinois Urbana-Champaign
- National Science Foundation (NSF)
- Industry partners and collaborators

We are grateful to all RQ owners, contributors, and collaborators who have contributed to the success 
of this program.

