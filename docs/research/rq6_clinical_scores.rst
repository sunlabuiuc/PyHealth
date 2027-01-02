RQ6: Do learned models beat the clinical scores clinicians already use?
=======================================================================

:Owner: John Wu (`@jhnwu3 <https://github.com/jhnwu3>`_)
:Target venue: set by the owner from the research terms (see :doc:`../research_initiative`)
:Status: open for claims

Question
--------

Clinicians already rely on validated bedside scores for many decisions: the Alvarado score and Pediatric Appendicitis Score, pediatric head-trauma rules, early warning scores such as NEWS2, MEWS and PEWS, and the rebound hyperbilirubinemia risk score. Under one protocol, do learned models beat these scores, by how much, for which patients, and at the operating points clinicians actually use?

Hypothesis
----------

Learned models beat the scores on discrimination, but the gain at each score's published cutoff is small, and on small pediatric datasets a well-calibrated logistic regression on the score's own inputs matches deep models. The scores' main weakness is calibration across subgroups, not ranking.

What is compared
----------------

- **Clinical scores** implemented as rule-based ``ModelBenchmark`` models, each citing its source and tested against published worked examples.
- **Learned models**: logistic regression and gradient boosting on the score's inputs, then on all available inputs; deep sequence models where the data are longitudinal; image models for the appendicitis ultrasound.

Datasets and tasks
------------------

Pediatric appendicitis: the public Regensburg Pediatric Appendicitis dataset (UCI 938). Pediatric head trauma: the PECARN public use dataset, under its data use agreement. Deterioration on general wards: MIMIC-IV (NEWS2 and MEWS; the adult counterpart of PEWS). Rebound hyperbilirubinemia: MIMIC-III neonatal records, if the cohort is large enough.

Protocol
--------

``ModelBenchmark`` with patient-level splits and seeds 42, 1337 and 2024; the score and the learned models see the same patients. AUROC and AUPRC with bootstrap CIs (``pyhealth/metrics/bootstrap.py``); sensitivity and specificity at each score's published cutoff and at matched alert rates (``alert_rate_metrics``); net benefit (``net_benefit``) and calibration; results by age group and sex (``subgroup_metrics`` in ``pyhealth/metrics/clinical.py``).

For **BTY-112** (``python examples/clinical_scores/pediatric_appendicitis_benchmark.py --root /path/to/regensburg --download --download-ultrasound --output-dir leaderboard/research/rq6``):

- **Dataset & tasks**: :class:`~pyhealth.datasets.RegensburgPediatricAppendicitisDataset` (`UCI 938 <https://archive.ics.uci.edu/dataset/938/regensburg+pediatric+appendicitis>`_; `Marcinkevics et al., 2023, Zenodo 10.5281/zenodo.7711412 <https://doi.org/10.5281/zenodo.7711412>`_, concept DOI `10.5281/zenodo.7669214 <https://doi.org/10.5281/zenodo.7669214>`_) and :class:`~pyhealth.tasks.PediatricAppendicitisTask` across ``diagnosis``, ``management`` (binary surgical vs conservative, plus optional 3-class ``multiclass``) and ``severity``. Because Regensburg adjudicated operated ``Diagnosis`` by pathology and conservative ``Diagnosis`` using follow-up and abdominal ultrasonography (including appendix diameter ``>= 6 mm``), ``diagnosis`` restricts inputs strictly to pre-ultrasound ``score_inputs`` (10 bedside items) and ``clinical_lab`` (all 30 pre-imaging clinical/lab variables, rejecting both ``all_tabular`` and ``include_ultrasound=True``), whereas post-ultrasound ``all_tabular`` (45 variables adding 15 preoperative ultrasound signs while excluding ``Appendix_Diameter``, ``Perforation``, ``Appendicular_Abscess``, ``Length_of_Stay``, and ``Diagnosis_Presumptive``, alongside targets, recorded scores, ``US_Number``, and free-text location notes; see ``EXCLUDED_LEAKAGE_COLUMNS``) and raw B-mode/Doppler views (:class:`~pyhealth.tasks.MultiViewUltrasoundProcessor`) are evaluated on ``management`` and ``severity``.
- **Scores vs. learned models**: :class:`~pyhealth.benchmarks.AlvaradoScoreModel` (:func:`~pyhealth.benchmarks.compute_alvarado_score`; `Alvarado, 1986 <https://doi.org/10.1016/S0196-0644(86)80993-3>`_, cutoffs ``>= 5`` and ``>= 7``) and :class:`~pyhealth.benchmarks.PediatricAppendicitisScoreModel` (:func:`~pyhealth.benchmarks.compute_pas_score`; `Samuel, 2002 <https://doi.org/10.1053/jpsu.2002.32893>`_, cutoffs ``>= 4, 6, 8``) — raw ``s / 10`` and train-only Platt-calibrated — compared against ``LogisticRegression``, :class:`~pyhealth.benchmarks.TabularHistGBM`, ``MLP``, and (on post-ultrasound ``management`` and ``severity``) :class:`~pyhealth.benchmarks.TabularUltrasoundFusion` (``ultrasound`` CNN/ResNet-18 and gated ``multimodal`` fusion over ``clinical_lab`` + raw ultrasound images) in ``DEFAULT_APPENDICITIS_MODELS``.
- **Shared splits & metrics**: Until ``BTY-110`` adds clinical-score support to ``ModelBenchmark``, :class:`~pyhealth.benchmarks.PediatricAppendicitisBenchmark` subclasses :class:`~pyhealth.benchmarks.Benchmark` directly so rule-based score models and :class:`~pyhealth.benchmarks.TabularHistGBM` (``fit_outside_trainer = True``) share identical ``(0.7, 0.1, 0.2)`` :class:`~pyhealth.datasets.PatientSplit` partitions across seeds ``(42, 1337, 2024)`` with :func:`~pyhealth.benchmarks.check_patient_overlap` and train-only processor fitting. It reports patient-bootstrap AUROC/AUPRC CIs, paired score-gain CIs (:func:`~pyhealth.benchmarks.pediatric_appendicitis.compare_appendicitis_models`), published-cutoff operating points (:func:`~pyhealth.benchmarks.pediatric_appendicitis.cutoff_operating_metrics`), ``alert_rate_metrics``, ``net_benefit`` (`Vickers & Elkin, 2006 <https://doi.org/10.1177/0272989X06295361>`_), ``calibration_bins``, and ``age_group``/``sex`` ``subgroup_metrics`` (``MIN_CELL = 11`` small-cell suppression, zero per-patient fields in ``result.json``).

For **BTY-114** (``python examples/clinical_scores/ward_deterioration_benchmark.py --root /path/to/mimic-iv/2.2 --output-dir leaderboard/research/rq6``; ``--demo`` runs a synthetic smoke test):

- **Dataset & task**: :class:`~pyhealth.tasks.WardDeteriorationMIMIC4` on :class:`~pyhealth.datasets.MIMIC4EHRDataset` (passing ``tables=["transfers", "labevents", "chartevents"]``; ``patients``, ``admissions``, and ``icustays`` are loaded automatically) or unified :class:`~pyhealth.datasets.MIMIC4Dataset` (optionally adding ``ed_root`` with ``triage`` and ``vitalsign``). Extracts general-ward transfer segments (excluding ICU, ED, and PACU careunits; ``"Neuro Stepdown"`` is treated as a step-down ward rather than an ICU unit) for adult admissions (``age >= 18``), predicts any subsequent ICU entry (earliest ICU transfer or ``icustays.intime`` strictly after general-ward entry within the same admission, including entries via intermediate units such as OR or PACU) or in-hospital death within 24 hours from observations available strictly at or before each prediction time ``t`` (24-hour lookback; labs gated by ``storetime`` falling back to ``charttime``, zero future leakage; default ``max_samples_per_admission=None`` retains all prediction times; missing oxygen-delivery and GCS records default to room air and Alert when core vitals are observed), and exposes both ``score_inputs`` (8 bedside inputs) and ``vitals_labs`` (26 vital, laboratory, and ward-context features). Because MIMIC-IV does not record structured clinician-prescribed 88-92% SpO2 targets, NEWS2 Scale 2 uses a configurable heuristic proxy (``infer_hypercapnic_scale2=True`` by default, setting ``hypercapnic_scale2=1`` when ``pCO2 > 45 mmHg`` and ``pH >= 7.35`` or ``pH`` is missing; set ``infer_hypercapnic_scale2=False`` to evaluate NEWS2 strictly on Scale 1).
- **Scores vs. learned models**: :class:`~pyhealth.benchmarks.NEWS2ScoreModel` (:func:`~pyhealth.benchmarks.compute_news2_score`; Royal College of Physicians 2017, SpO2 Scale 1 and hypercapnic Scale 2, cutoffs ``>= 5`` and ``>= 7``) and :class:`~pyhealth.benchmarks.MEWSScoreModel` (:func:`~pyhealth.benchmarks.compute_mews_score`; Subbe et al., 2001, cutoffs ``>= 3, 4, 5``) — raw and train-only Platt-calibrated — compared against ``LogisticRegression``, :class:`~pyhealth.benchmarks.TabularHistGBM`, and ``MLP`` in :class:`~pyhealth.benchmarks.WardDeteriorationBenchmark` using identical ``(0.7, 0.1, 0.2)`` :class:`~pyhealth.datasets.PatientSplit` partitions across seeds ``(42, 1337, 2024)`` with patient-clustered bootstrap CIs, paired score-gain CIs, published-cutoff metrics, ``alert_rate_metrics``, ``net_benefit``, ``calibration_bins``, and ``age_group``/``sex`` ``subgroup_metrics`` (``MIN_CELL = 11``).

The paper
---------

- **Main table**: Score vs. best learned model per task: AUROC and AUPRC (95% CI), sensitivity and specificity at the score's cutoff, and net benefit.
- **Main figure**: Decision curves per task, with the score, the best learned model and treat-all/treat-none.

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
   * - `BTY-110 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Main (step 1 of 2)
     - Clinical scores as benchmark models
   * - `BTY-111 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Main (step 2 of 2)
     - Main analysis
   * - `BTY-112 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Pediatric appendicitis: scores vs. learned models
   * - `BTY-113 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Pediatric head trauma: decision rules vs. learned models
   * - `BTY-114 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Early warning scores vs. learned models for deterioration
   * - `BTY-115 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Rebound hyperbilirubinemia in newborns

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
``leaderboard/research/rq6/<dataset>/<task>/<model>/``, the exact command and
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
- ``net_benefit``, ``alert_rate_metrics`` and ``subgroup_metrics`` in ``pyhealth/metrics/clinical.py``
- ``MIMIC4Dataset`` and ``MIMIC3Dataset`` (``pyhealth/datasets``)
- image dataset classes such as ``HAM10000Dataset`` (``pyhealth/datasets/ham10000.py``) as a pattern for the ultrasound images
