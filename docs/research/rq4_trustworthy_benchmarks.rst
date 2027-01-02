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
   * - `BTY-96 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Main (step 1 of 3)
     - Uncertainty and calibration in result.json
   * - `BTY-97 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Main (step 2 of 3)
     - Trivial-baseline suite
   * - `BTY-98 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Main (step 3 of 3)
     - Main analysis
   * - `BTY-99 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Subgroup attributes for every leaderboard dataset
   * - `BTY-100 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Robustness to missing history
   * - `BTY-101 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Leakage checks
   * - `BTY-102 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Label audits
   * - `BTY-103 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - New criteria on the leaderboard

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
``leaderboard/research/rq4/<dataset>/<task>/<model>/``, the exact command and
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

- ``pyhealth/metrics/bootstrap.py``, ``calibration.py``, ``group_fairness.py`` and ``clinical.py``
- ``masked_history_batches`` in ``pyhealth/benchmarks/robustness.py``
- ``examples/calibration_and_bootstrap_ci.py``
- ``leaderboard/model/leaderboard.yaml``
- the length-only baseline in ``examples/joint_seq_image_physionet2019_sepsis.py``

Missing-history robustness protocol (BTY-100)
---------------------------------------------

:mod:`pyhealth.benchmarks.robustness` implements the missing-history arm of the
RQ4 protocol:

- **Datasets and tasks**: any ``ModelBenchmark`` task YAML (`YAIB
  <https://github.com/rvandewater/YAIB>`_ MIMIC-IV, MIMIC-III, eICU, or
  PhysioNet 2019 sepsis via ``--task-yaml``), plus two built-in
  open suites in ``examples/missing_history_robustness.py``: (1) a 240-patient
  synthetic multimodal longitudinal EHR cohort
  (``SyntheticMultimodalOutcomeTask``: nested ``conditions`` and ``procedures``
  visit histories, continuous ``vitals`` time series, and unmasked static
  ``demographics``) and (2) 30-day readmission prediction
  (``ReadmissionPredictionMIMIC3``) on the bundled open MIMIC-III demo cohort
  (`Johnson et al., 2016 <https://doi.org/10.1038/sdata.2016.35>`_; 12 of the
  100 demo patients have multiple admissions, leaving 2 test patients and
  2--14 test samples per seed, so full credentialed cohorts should be used for
  stable rankings).
- **Models compared**: ``MLP``, ``RNN``, ``Transformer`` (`Vaswani et al., 2017
  <https://arxiv.org/abs/1706.03762>`_), and ``RETAIN`` (`Choi et al., 2016
  <https://arxiv.org/abs/1608.05745>`_), or any model list in ``--task-yaml``.
- **Splits and seeds**: shared ``PatientSplit`` (``0.7/0.15/0.15`` on built-in
  suites; ``0.8/0.1/0.1`` on YAIB YAMLs) over seeds ``[42, 1337, 2024]``
  (``MISSING_HISTORY_SEEDS``). Feature processors are fitted on ``train`` only
  via ``dataset.set_task(task, split=...)``, checkpoints are selected by
  validation loss, and missing-history evaluation runs on ``test`` without
  retraining.
- **Corruption and metrics**: ``historical_feature_keys`` and
  ``masked_history_batches``, seeded by ``(seed, patient_id, field)``, hide
  each historical observation via an independent Bernoulli draw at rates
  ``10%``, ``20%``, ``30%``, ``40%``, and ``50%`` (``MISSING_HISTORY_RATES``).
  Automatic field detection selects sequential and temporal processor types
  while leaving ``MultiHotProcessor``, ``TensorProcessor``, single-level
  ``"single"`` ``JaggedFeatureProcessor`` fields, and labels unchanged; pass
  ``feature_keys`` or ``task.missing_history_fields`` when a task encodes a
  static token list with ``SequenceProcessor`` or sequential history with
  ``TensorProcessor``. ``evaluate_missing_history`` and
  ``MissingHistoryBenchmark`` report clean and per-rate ``roc_auc``, ``pr_auc``
  and ``accuracy``, ``corrupted_mean``, normalized trapezoidal
  ``au_missing_curve``, ``mean_drop``, and ``max_drop`` in aggregate
  ``result.json``, plus Kendall's tau-b (`Kendall, 1945
  <https://doi.org/10.1093/biomet/33.3.239>`_) and pairwise rank inversions in
  ``rank_stability.json`` via ``kendall_tau_b`` and ``rank_stability_report``.
  ``MissingHistoryBenchmark`` defaults to ``save_artifacts=True`` in Python
  (matching ``ModelBenchmark``), while ``examples/missing_history_robustness.py``
  leaves per-seed artifacts off by default so CLI runs into
  ``leaderboard/research/rq4`` write only aggregate JSON files unless
  ``--save-artifacts`` is passed.
- **One-command reproduction**:

.. code-block:: bash

    python examples/missing_history_robustness.py \
        --output-dir leaderboard/research/rq4

Trust criteria on the leaderboard (BTY-103)
-------------------------------------------

``leaderboard/model/run.py`` adds the criteria declared in
``leaderboard/model/leaderboard.yaml`` to ``leaderboard.json``. Each criterion
names a source folder under ``env.yaml``'s ``output_dir`` and a key path inside
``<task id>/<model id>/result.json``:

- **Confidence intervals and calibration**: per-seed bootstrap intervals, ECE
  and Brier score, once ``ModelBenchmark`` saves them (BTY-96). ECE and Brier
  score must also be listed in the task file's ``training.metrics``.
- **Robustness**: performance with 50% of the history removed and the mean drop
  over the rates that were run (10--50% by default), from
  ``MissingHistoryBenchmark`` run on the leaderboard task files with
  ``<output_dir>/missing_history`` as its output directory. Only the version is
  compared with the board, so run it with the seeds of the task file.
- **Trivial baselines**: the gain over the best trivial baseline of the same
  task, once the baselines are models of the task files (BTY-97).
- **Fairness**: the AUROC of the worst sex subgroup, once the model's
  ``result.json`` holds it (BTY-99).

A value is ``null`` until a result of the model's current version holds it. See
:func:`pyhealth.benchmarks.add_criteria` for the output format.
