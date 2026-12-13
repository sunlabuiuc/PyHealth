RQ2: Can an LLM with coding tools out-interpret existing feature-attribution methods?
=====================================================================================

:Owner: to be assigned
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

.. list-table::
   :widths: 15 25 60
   :header-rows: 1

   * - Bounty
     - Role
     - Work
   * - `BTY-82 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Lead (first author)
     - LLM-agent interpreter and benchmark (StageNet, MIMIC-IV)
   * - `BTY-83 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Sub-bounty (co-author)
     - Planted-signal benchmark
   * - `BTY-84 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Sub-bounty (co-author)
     - Weights-and-neurons mode
   * - `BTY-85 <https://github.com/sunlabuiuc/PyHealth/issues/1489>`_
     - Sub-bounty (co-author)
     - Interpretation on YAIB tasks

Claim a bounty by opening a pull request titled ``[BTY-<id>] ...``. A claim
lapses after 21 days with no activity on its pull request.

Results contract
----------------

Each pull request delivers code **and its own results**:

- the aggregate ``result.json`` files the benchmark writes (means and
  standard deviations over seeds; no per-patient outputs), under
  ``leaderboard/research/rq2/<dataset>/<task>/<model>/``;
- the exact command and the commit it ran on;
- tests on demo or synthetic data.

Run on any dataset you may use: public data, or credentialed data under your
own data use agreement. Maintainers rerun a subset to verify your results and
complete the grid on credentialed data. Never send credentialed data to a
third-party LLM API.

Builds on
---------

- ``examples/interpretability/mp_stagenet_mimic4_interpret.py``
- ``BaseInterpreter`` and the ``Interpretable`` API in ``pyhealth/interpret``
- LLM backends in ``pyhealth/autoimprove/utils/llm.py`` and the sandbox in ``pyhealth/autoimprove/utils/sandbox.py``
