RQ2: Can an LLM with coding tools out-interpret existing feature-attribution methods?
=====================================================================================

:Owner: John Wu (`@jhnwu3 <https://github.com/jhnwu3>`_)
:Target venue: set by the owner from the research terms (see :doc:`../research_initiative`)
:Status: open for claims

Question
--------

Can an LLM agent with coding tools produce feature attributions for a deep clinical model that are more faithful than existing methods, and can it interpret the model's weights and neurons directly?

Hypothesis
----------

An agent that can probe the model (perturb inputs, read gradients, call other interpreters) matches or beats the best single attribution method on faithfulness, at a measurable cost; reading weights alone recovers simple planted rules but not complex ones.

What is compared
----------------

- **LLM agent**: ``LLMAgentInterpreter``, a new ``BaseInterpreter`` with tool ablations.
- **Attribution methods**: Integrated Gradients, DeepLIFT, GIM, IG-GIM, SHAP, LIME, the attribution ensembles and a random baseline (``pyhealth/interpret/methods``).

Datasets and tasks
------------------

Stage 1: StageNet on MIMIC-IV in-hospital mortality. A synthetic planted-signal task with known true features. Stage 2: YAIB mortality and kidney function.

Protocol
--------

``evaluate_attribution`` (``pyhealth/metrics/interpretability``) with comprehensiveness and sufficiency at 1, 5, 10, 20 and 50%; precision and recall at k against planted features; simulation scores for neuron descriptions; cost in tokens and wall time.

For **BTY-87** (``python examples/interpretability/planted_signal_benchmark.py --output-dir leaderboard/research/rq2``):

- **Cohorts**: :class:`~pyhealth.tasks.PlantedSignalTask` generates ``single``, ``conjunctive``, and ``temporal_order`` cohorts with single-token and reversed-order hard negatives (onset at index 0, progression at index >= 1; ``Transformer``'s index-0 readout gives local gradients a mild index-0 prior where index-0 heuristics score ``(1 + 1/(L - 1)) / 2`` at ``k = 2``).
- **Shared benchmark setup**: :class:`~pyhealth.benchmarks.PlantedSignalBenchmark` shares ``(0.7, 0.15, 0.15)`` :class:`~pyhealth.datasets.PatientSplit`, train-only processors, ``MLP``/``Transformer`` (`Vaswani et al., 2017 <https://arxiv.org/abs/1706.03762>`_) checkpoints (15 epochs by default in Python; 20 epochs via CLI ``--epochs 20``), and paired RNG streams across seeds ``(42, 1337, 2024)``.
- **Compared baselines**: ``random``, ``input_x_gradient`` (`Shrikumar et al., 2016 <https://arxiv.org/abs/1605.01713>`_), ``ig`` (`Sundararajan et al., 2017 <https://arxiv.org/abs/1703.01365>`_), ``deeplift`` (`Shrikumar et al., 2017 <https://arxiv.org/abs/1704.02685>`_), ``gim``/``ig_gim`` (`Edin et al., 2025 <https://arxiv.org/abs/2505.17630>`_), ``shap`` (`Lundberg & Lee, 2017 <https://arxiv.org/abs/1705.07874>`_), ``lime`` (`Ribeiro et al., 2016 <https://arxiv.org/abs/1602.04938>`_), and ``avg_ensemble`` (`Rieger & Hansen, 2019 <https://arxiv.org/abs/1903.00519>`_; `Chen et al., 2023 <https://arxiv.org/abs/2312.06255>`_).
- **Recovery & cost scoring**: :func:`~pyhealth.metrics.interpretability.evaluate_feature_recovery` averages tie-aware, padding-safe ``Precision@k``/``Recall@k``/``F1@k`` (``PLANTED_SIGNAL_KS = (1, 2, 3, 5)`` vs metric ``DEFAULT_RECOVERY_KS = (1, 3, 5, 10)``) over samples with valid planted features (``n_evaluated_samples``), and reports token/wall-time cost over ``n_total_samples``.
- **Faithfulness**: Computes valid-only ERASER comprehensiveness and sufficiency (`DeYoung et al., 2020 <https://arxiv.org/abs/1911.03429>`_) aligned with :class:`~pyhealth.metrics.interpretability.Evaluator` under ``sample_filter`` (default ``y_prob >= 0.5``, ``n_faithfulness_samples``), breaking boundary score ties uniformly across valid positions, using coordinate-wise valid means for ``"mean"`` float ablation, and setting removed integer codes to ``0`` (retaining the first valid token if all are removed).

The paper
---------

- **Main table**: Comprehensiveness, sufficiency and cost per method, including each tool ablation of the agent.
- **Main figure**: Feature recovery on the planted-signal task, by method and signal complexity.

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
   * - `BTY-84 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Main (step 1 of 3)
     - LLM-agent interpreter
   * - `BTY-85 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Main (step 2 of 3)
     - Benchmark on StageNet and MIMIC-IV mortality
   * - `BTY-86 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Main (step 3 of 3)
     - Tool ablations and main analysis
   * - `BTY-87 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Planted-signal benchmark with ground-truth features
   * - `BTY-88 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Weights-and-neurons mode
   * - `BTY-89 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Smaller
     - Interpretation on YAIB tasks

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
``leaderboard/research/rq2/<dataset>/<task>/<model>/``, the exact command and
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

- ``examples/interpretability/mp_stagenet_mimic4_interpret.py``
- ``BaseInterpreter`` and the ``Interpretable`` API in ``pyhealth/interpret``
- LLM backends in ``pyhealth/autoimprove/utils/llm.py`` and the sandbox in ``pyhealth/autoimprove/utils/sandbox.py``
