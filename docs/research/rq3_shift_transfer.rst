RQ3: Do clinical models hold up across hospitals, time and datasets?
====================================================================

:Owner: John Wu (`@jhnwu3 <https://github.com/jhnwu3>`_)
:Target venue: set by the owner from the research terms (see :doc:`../research_initiative`)
:Status: open for claims

Question
--------

How much do specialized models, foundation models and feature-engineered models lose under site, temporal and dataset shift? Does their calibration survive, and do conformal prediction sets keep their coverage?

Hypothesis
----------

All model families lose discrimination under shift, calibration degrades more than AUROC, and a small labeled sample from the new site recovers most of the calibration loss.

What is compared
----------------

- The same three model families as RQ1, trained on a source population and tested on a target population.
- Post-hoc calibration and conformal methods from ``pyhealth/calib``.

Datasets and tasks
------------------

PhysioNet 2019 sepsis, hospital A to B (public; ``pyhealth/tasks/physionet2019_sepsis.py``); eICU by ``hospitalid``; MIMIC-IV by ``anchor_year_group`` (temporal); MIMIC-IV to eICU and back on the shared YAIB tasks.

Protocol
--------

Shift protocols in ``pyhealth.benchmarks``: processors fit on source training data only; in-distribution and shifted test sets scored with the same metrics (AUROC, AUPRC, ECE, Brier, bootstrap CIs); conformal coverage gap and set size; recalibration curves against the number of target-site labels.

The paper
---------

- **Main table**: In-distribution vs. shifted AUROC, AUPRC and ECE per model family and shift.
- **Main figure**: Conformal coverage gap under each shift, and ECE against the number of target-site labels used for recalibration.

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
   * - `BTY-90 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Main (step 1 of 3)
     - Shift protocols
   * - `BTY-91 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Main (step 2 of 3)
     - Results across model families
   * - `BTY-92 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Main (step 3 of 3)
     - Main analysis
   * - `BTY-93 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Conformal coverage under shift
   * - `BTY-94 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Recalibration on a new site
   * - `BTY-95 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - MIMIC-IV and eICU transfer on YAIB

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
``leaderboard/research/rq3/<dataset>/<task>/<model>/``, the exact command and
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

- the hospital split in ``examples/joint_seq_image_physionet2019_sepsis.py``
- ``examples/conformal_eeg/*_covariate_shift_conformal.py`` and ``examples/label_shift_conformal.py``
- ``examples/logistic_recalibration_new_site.py``
- ``pyhealth/tasks/yaib_mimic4.py`` and ``pyhealth/tasks/yaib_eicu.py``

Target-site recalibration protocol (BTY-94)
-------------------------------------------

:mod:`pyhealth.benchmarks.recalibration` implements the RQ3 new-site
recalibration arm:

- **Protocol**: source models and processors are fitted once per model on
  source-site training data (fixed ``train_seed``); evaluation ``seeds`` vary
  the patient-level split of target-site patients into a held-out test set and
  a patient-disjoint nested calibration pool evaluated across label budgets
  ``[25, 50, 100, 250, 500]``.
- **Methods**: uncalibrated baseline, :class:`~pyhealth.calib.calibration.LogisticRecalibration`
  (``"intercept"`` and ``"intercept_slope"``) and
  :class:`~pyhealth.calib.calibration.TemperatureScaling`.
- **Metrics**: ECE, Brier score, NLL, calibration-in-the-large, AUROC, AUPRC,
  patient-clustered bootstrap 95% CIs (for ECE, Brier, AUROC and AUPRC),
  negative-slope fit counts, ECE recovery fraction and normalized area under
  the ECE-vs-budget curve in aggregate-only ``result.json`` files.
- **One-command reproduction**:

.. code-block:: bash

    python examples/recalibration_new_site_benchmark.py \
        --output-dir leaderboard/research/rq3
