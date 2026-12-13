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
3. **Build and share results.** Your pull request delivers the code and your own results (see the
   results contract below). The RQ's owner reviews it and checks in with everyone working on the RQ
   on a fixed schedule.
4. **Write the paper.** When the lead bounty and enough sub-bounties are merged, maintainers complete
   the experiment grid and the authors write the paper together, aimed at the next research term.

Authorship
~~~~~~~~~~

- **Lead bounty**: the benchmark harness and main analysis that answer the RQ. Whoever completes it
  is **first author** of the RQ's paper.
- **Sub-bounties**: protocols, metrics, models and result batches that the lead depends on. Each says
  "Part of BTY-<id>". Completing one earns **co-authorship**.
- **RQ owner**: a maintainer who defined the RQ, reviews its pull requests and is the paper's senior
  author.

Expectations
~~~~~~~~~~~~

- **You don't need to stay for a whole research cycle.** Bounties are sized to a few weeks of
  work, and your authorship is earned when your bounty merges. The RQ owner carries the paper from
  the first bounty to submission, and you are kept in the loop as an author.
- **Claims lapse after 21 days** with no activity on the pull request (commits, comments or edits),
  so stalled work is freed for others. Any update renews the claim, and a lapsed bounty can be
  claimed again.
- **Results contract.** Each pull request delivers the harness's aggregate ``result.json`` files
  (means and standard deviations over seeds, no per-patient outputs) under
  ``leaderboard/research/rq<N>/``, the exact command and commit, and tests on demo or synthetic
  data. Run on any data you may use, public or credentialed under your own data use agreement.
  Maintainers rerun a subset to verify and complete the grid on credentialed data.
- **Data use.** Never send credentialed data (MIMIC, eICU and other PhysioNet datasets) to a
  third-party LLM API. Use an approved service or a local model, and stubs in tests.
- **Review.** Research pull requests are reviewed against their RQ's protocol (see
  :doc:`how_to_contribute`): a documented protocol, runnable experiments, the same splits and seeds
  for every method, and no leakage.

Open Research Questions
-----------------------

.. list-table::
   :widths: 8 52 20 20
   :header-rows: 1
   :class: research-table

   * - RQ
     - Question
     - Lead bounty
     - Sub-bounties
   * - 1
     - :doc:`Are EHR foundation models better than specialized and feature-engineered models? <research/rq1_foundation_models>`
     - BTY-77
     - BTY-78 to 81
   * - 2
     - :doc:`Can an LLM with coding tools out-interpret existing feature-attribution methods? <research/rq2_llm_interpreters>`
     - BTY-82
     - BTY-83 to 85
   * - 3
     - :doc:`Do clinical models hold up across hospitals, time and datasets? <research/rq3_shift_transfer>`
     - BTY-86
     - BTY-87 to 89
   * - 4
     - :doc:`Do leaderboard rankings survive uncertainty, calibration, fairness and robustness? <research/rq4_trustworthy_leaderboard>`
     - BTY-90
     - BTY-91 to 93
   * - 5
     - :doc:`Are benchmark gains real, or shortcuts? <research/rq5_shortcuts_validity>`
     - BTY-94
     - BTY-95 to 96
   * - 6
     - :doc:`Do PyHealth's paper ports reproduce their papers? <research/rq6_port_reproducibility>`
     - BTY-97
     - BTY-98 to 101

Have a question that fits ``pyhealth.benchmarks``? Propose it on
`Discord <https://discord.gg/mpb835EHaX>`_ as an RQ card: question, hypothesis, protocol and the
paper's main table.

Who Can Join
------------

Anyone. We don't care about your title or institution; we ask that you write decent-quality code and
are self-driven. There is no application to get started: claim a bounty.

- **Past bounty contributors are already qualified.** If you have completed a bounty of either kind,
  you are welcome in PHRI; pick an RQ and claim a bounty.
- **Two kinds of bounties.** *Research bounties* (category ``research``) are PHRI and come with
  authorship. *Contribution bounties* (paper ports, datasets, tasks) are credited on
  `pyhealth.dev <https://pyhealth.dev/bounties.html>`_ and in the DL4H course, without an authorship
  promise; they remain a good way to learn the codebase.
- **Industry collaboration.** If you are interested in working with our industry partners, also fill
  in the `application form <https://docs.google.com/forms/d/e/1FAIpQLSc96iNxjnQPaCWc8ml8eEsxFgZlIQI6XxkNslM9A8G9LILe_Q/viewform?usp=publish-editor>`_.

**Format**: remote, through pull requests and Discord. **Time commitment**: whatever a bounty needs;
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

1. **Authorship**: first authorship for a lead bounty, co-authorship for a sub-bounty, on a paper planned from day one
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

