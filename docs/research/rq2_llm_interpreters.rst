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

The paper
---------

- **Main table**: Comprehensiveness, sufficiency and cost per method, including each tool ablation of the agent.
- **Main figure**: Feature recovery on the planted-signal task, by method and signal complexity.

Every number in the paper comes from code merged into PyHealth, so the paper
and its benchmark ship together.

Bounties
--------

The **lead track** is the critical path to the paper, split into steps of a
few weeks each. **Sub-bounties** add protocols, metrics, models and results.

.. list-table::
   :widths: 14 26 60
   :header-rows: 1

   * - Bounty
     - Role
     - Work
   * - `BTY-84 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Lead track (step 1 of 3)
     - LLM-agent interpreter
   * - `BTY-85 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Lead track (step 2 of 3)
     - Benchmark on StageNet and MIMIC-IV mortality
   * - `BTY-86 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Lead track (step 3 of 3)
     - Tool ablations and main analysis
   * - `BTY-87 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Sub-bounty
     - Planted-signal benchmark with ground-truth features
   * - `BTY-88 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Sub-bounty
     - Weights-and-neurons mode
   * - `BTY-89 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`__
     - Sub-bounty
     - Interpretation on YAIB tasks

Claim a bounty by opening a pull request titled ``[BTY-<id>] ...``; teams can
claim one together. A claim lapses after 21 days with no activity on its pull
request.

Completing a bounty
-------------------

A bounty is complete when its pull request merges **and** you present the
work to the RQ owner (a short call or a recorded walkthrough with slides):

- what you built and how it fits the RQ's protocol;
- how to run it, from a clean checkout, with one command;
- your results, and how they compare to what the card expects;
- what is left, and anything that surprised you.

Each pull request also delivers the aggregate ``result.json`` files the
benchmark writes (no per-patient outputs) under
``leaderboard/research/rq2/<dataset>/<task>/<model>/``, the exact command and
commit, and tests on demo or synthetic data.

Authorship
----------

See :doc:`../research_initiative` for the full rules. In short: the RQ owner
decides authorship on the quality of the work. Whoever delivers the lead
track's critical path and stays through writing is first author; sub-bounties,
merged lead steps and partial work earn co-authorship. Running the full
experiments on your own compute or credentialed data puts your results
straight into the paper and counts toward author order.

Builds on
---------

- ``examples/interpretability/mp_stagenet_mimic4_interpret.py``
- ``BaseInterpreter`` and the ``Interpretable`` API in ``pyhealth/interpret``
- LLM backends in ``pyhealth/autoimprove/utils/llm.py`` and the sandbox in ``pyhealth/autoimprove/utils/sandbox.py``
