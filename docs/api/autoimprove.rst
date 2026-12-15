AutoImprove
===========

:mod:`pyhealth.autoimprove` improves a pipeline for you. You give it training
and validation splits, your current configuration (the *baseline*) and a
budget. It then repeats one loop:

1. **Propose.** A few agents each propose an attempt: a model with its
   arguments and training settings, new input features, or a model they write
   themselves. Each agent follows a strategy (explore, refine, crossover,
   contrastive), plus any instructions you give in plain text.
2. **Run and score.** Every attempt is trained and scored on the same
   patient-grouped folds of the training split (or on the validation split).
   A round's attempts can run in parallel.
3. **Review.** The proposer rewrites a short list of *lessons* from the
   results, which the next round's prompts build on, and the current
   selection is updated.

The loop stops when the rounds, the trial or time budget, or the patience
(rounds without progress) run out. The design follows
`codegen-classroom <https://github.com/google-research/codegen-classroom>`_.

Proposals come from an LLM (:class:`~pyhealth.autoimprove.LLMProposer`, with
:class:`~pyhealth.autoimprove.ClaudeLLM`,
:class:`~pyhealth.autoimprove.OpenAILLM`,
:class:`~pyhealth.autoimprove.GeminiLLM`, or any ``llm(system, prompt) -> str``
callable), or from random search
(:class:`~pyhealth.autoimprove.RandomProposer`), which needs no API key.
Lessons can also carry over to later runs (``output.lessons_path``), so the
search improves the guidance it runs on as well as the pipeline.

A run's settings live in a YAML file (:class:`~pyhealth.autoimprove.RunConfig`;
every key is checked, so a typo is an error):

.. code-block:: yaml

    # runs/mortality.yaml
    search:
      proposals_per_round: 3          # agents, so attempts per round
      mode: batched                   # all propose, then all are scored
      workers: 3                      # trials trained at once
      instructions: Prefer models a clinician can read.
    budget:   {rounds: 5, patience: 2}
    baseline: {model: RNN, model_params: {hidden_dim: 128}, train_params: {epochs: 10}}
    proposer: {type: llm, backend: claude}
    evaluation: {cv_folds: 5}         # score by patient-grouped CV
    output:   {run_dir: runs/mortality}

.. code-block:: python

    from pyhealth.autoimprove import AutoImprover
    from pyhealth.datasets import PatientSplit

    train, val, test = dataset.set_task(task, split=PatientSplit((0.7, 0.1, 0.2)))
    improver = AutoImprover(train, val, "runs/mortality.yaml", task=task)
    result = improver.run()          # resumes if runs/mortality has trials
    print(result.summary())          # validation leaderboard
    improver.attribute()             # what each changed setting contributed
    print(improver.evaluate_on_test(test))  # selected vs baseline, once, on test
    improver.report()                # runs/mortality/report.html, .md, .json

Choosing a config you can trust
-------------------------------

A search ranks many configs on the same data, so the top score is partly
luck. On a small validation split this luck can dominate: the winner looks
best on validation and does worse on test. Three settings guard against it.

- ``evaluation.cv_folds: 5`` scores every trial by patient-grouped cross-validation over
  the training split (:func:`~pyhealth.autoimprove.patient_folds`). The
  validation split is then used only for early stopping. Each trial trains
  ``cv_folds`` models.
- ``evaluation.promote_se: 1.0`` (the default with ``cv_folds``) decides which trials
  are *candidates*. All trials share the same folds, so each is compared
  with the baseline fold by fold. A trial is a candidate if its gain has a
  lower bound above 0: the mean minus one standard error of the per-fold
  differences. A config with a higher mean but an inconsistent gain is not
  a candidate, and the baseline stays selected unless some trial qualifies.
- ``evaluation.one_se: true`` (the default) picks among the candidates by the one-SE
  rule (:func:`~pyhealth.autoimprove.select_simplest`). The selection is the
  most interpretable candidate whose score is within one paired standard
  error of the best candidate's. Interpretability is a rung on a ladder
  (:meth:`~pyhealth.autoimprove.SearchSpace.rung`): 1 for logistic
  regression, whose coefficients read as odds ratios; 2 for depth-1 XGBoost,
  an additive model with one effect curve per input; 3 for shallow trees and
  MLPs; 4 for deeper trees and sequence models. When two models are within
  noise of each other, the one a clinician can check wins, and the report
  states what that choice cost. ``evaluation.one_se: false`` selects the
  candidate with the highest lower bound instead
  (:func:`~pyhealth.autoimprove.select_trial`).

The run's report
----------------

Every trial is a record in the run's decision log, ``trials.jsonl``. It holds
the config with the proposer's rationale and expectation, both written
before the trial ran; the trial it was changed from (``parent``); what
changed (``change``); and the scores. LLM proposers are asked for the
expectation and the parent with every proposal.

- :meth:`~pyhealth.autoimprove.AutoImprover.attribute` measures what each
  changed setting of the selected trial contributed. It reverts the settings
  one at a time and scores each reverted config on the same folds. This
  answers "which of the five changes helped?" with a measurement, not a
  guess.
- :meth:`~pyhealth.autoimprove.AutoImprover.report` writes ``report.html``,
  ``report.md`` and ``report.json``. They contain:

  - the selected model and its settings in plain words;
  - why it was selected: the candidates, the ladder rung, and the price of
    interpretability against the best candidate;
  - the attribution;
  - the test comparison;
  - the reasoning trace: a timeline, every trial with its hypothesis, change,
    result and verdict, what worked and what didn't (from pairs of trials
    that differ in one setting), and the lessons.

  Every statement is labelled by its evidence. *Measured* means a score from
  the log. *Tested* means a controlled comparison. *Hypothesis* means a
  proposer's rationale or lesson. Numbers in the lessons that match nothing
  in the log are flagged
  (:func:`~pyhealth.autoimprove.unverified_numbers`).
- :func:`~pyhealth.autoimprove.load_run` rebuilds the report from a run
  directory alone, with no data or model. It also works on runs made before
  this version: the parent of each trial is then inferred and marked as
  such.

Explaining the model in clinical terms
--------------------------------------

A model a clinician can't check won't be used. Give the improver the task's
card (:class:`~pyhealth.tasks.TaskCard`, from ``task.task_card()``). The card
records the design choices with their rationale and has a dictionary of the
features: meaning, clinical group and expected direction of effect. Then:

.. code-block:: python

    improver = AutoImprover(train, val, config, task=task)  # or task=task.task_card()
    result = improver.run()
    improver.attribute()       # what each changed setting contributed
    improver.explain()         # how the selected model decides
    improver.evaluate_on_test(test, subgroups={"sex": sex, "age band": band})
    for flag in improver.flags():       # items for a clinician
        print(flag["id"], flag["detail"])
    improver.approve("direction:spo2_n", reviewer="...", note="...")
    improver.report()

- :meth:`~pyhealth.autoimprove.AutoImprover.explain` attributes the selected
  model's predictions to its inputs. Trees use exact TreeSHAP; torch models
  use integrated gradients, which are exact for logistic regression.
  Attributions are measured on training samples (the test set stays
  untouched until :meth:`~pyhealth.autoimprove.AutoImprover.evaluate_on_test`),
  so they describe what the model learned, not how it does on new patients.
  It reports:

  - importance by clinical factor group;
  - the top features with their meaning;
  - the shape of each one's effect, in bins of at least 11 patients;
  - each feature's learned direction, checked against the card's expected
    direction;
  - how many top features the fold models share.
- :meth:`~pyhealth.autoimprove.AutoImprover.evaluate_on_test` adds clinical
  performance (:mod:`pyhealth.metrics.clinical`):

  - calibration;
  - what flagging the top 5, 10 or 20% of risk would catch;
  - net benefit;
  - results within each subgroup.
- :meth:`~pyhealth.autoimprove.AutoImprover.flags` lists what a clinician
  should decide on before the model is used:

  - a missing task card;
  - a top feature the card doesn't describe;
  - a learned effect opposite to the expected one, which can come from a
    wrong expectation, confounding by indication, overlap with a related
    feature, a coding artifact, a data error or leakage;
  - poor calibration;
  - a large gap between subgroups;
  - no signal: on binary cross-validation, the selection and the baseline
    don't clearly beat chance (skipped above 50,000 training samples).

  :meth:`~pyhealth.autoimprove.AutoImprover.approve` records each decision
  in ``review.json``, and the report shows it.
- The report then also has *How it decides*, *Performance in clinical terms*,
  *Clinician review*, and a checklist of where it covers the main items of
  the TRIPOD+AI reporting guideline (Collins et al., BMJ 2024).

Reports and saved files hold aggregates only. Every bin and subgroup count
below 11 patients is suppressed, and effect-bin cut points are midpoints, not
patient values.

Lessons saved to ``output.lessons_path`` are stored per search, keyed by the inputs,
the label and the models in the search space. A run reads only the lessons
learned on the same kind of search, and the lessons may mention only models
that the space allows.

Models that cannot read your inputs
-----------------------------------

Not every model reads every input type. XGBoost, for example, needs
fixed-width columns and rejects code sequences. Before searching, the
improver gives each model in the space one training step on a few training
samples (:func:`~pyhealth.autoimprove.check_models`). Models that fail are
removed from the space, logged with the error, and listed in
``ImproveResult.dropped_models``, so no trial is spent on them. If the
baseline's model fails, ``run()`` stops with the error instead. Set
``evaluation.check: false`` to skip the check.

Features as data
----------------

New inputs are written as specs (JSON), never as code
(:class:`~pyhealth.autoimprove.FeatureSpace`). A spec combines a fixed set of
operators over PyHealth's event log:

- ``count``, ``exists``, ``days_since``, ``stat`` (min, max, mean, last,
  slope), ``n_distinct``, ``trend`` and ``blocks_with``, each over events
  matching a selector in a window that ends strictly before the prediction
  time t;
- ``ratio``, ``diff``, ``band`` and ``ge`` thresholds, ``any``, ``cross``,
  and ``column`` for an existing task feature.

Every spec must carry its clinical ``rationale``, and may give its expected
``direction``.
Its column name and plain-language definition are generated from the spec
itself, so the sentence a clinician reviews is exactly what was computed:

.. code-block:: python

    fs = FeatureSpace(base_dataset, time_key="landmark",   # or FeatureSpace.from_task
                      time_word="the landmark")
    specs = [{"op": "ge", "x": 3,
              "of": {"op": "count", "window": 365,
                     "select": {"event_type": "med_orders", "group": "SABA"}},
              "rationale": "frequent reliever use signals poor control",
              "direction": "+"}]
    for row in fs.check(specs, train):    # definition, coverage, future-blind
        print(row["definition"])          # 1 if there were 3 or more SABA orders
                                          # in the 365 days before the landmark, else 0
    specs = fs.validate_many(specs)
    train_fe = fs.augment(train, specs)   # adds an "engineered" tensor field;
                                          # future-blind test on every sample
    val_fe = fs.augment(val, specs, stats=train_fe.stats)

- **Refusals.** An unknown operator, group or attribute, a window outside the
  menu, a ``where`` value that fewer than 11 patients have, a missing
  rationale or a ninth feature is refused with a reason.
- **The future-blind test.** :meth:`~pyhealth.autoimprove.FeatureSpace.future_blind`
  computes every spec twice: on the full record, and on the record as known
  at t. Rows dated at or after t are removed. The values of rows known only
  later, such as a stay's length known at discharge (``known_at``), are
  blanked. Derived events are rebuilt from the truncated record. Any
  difference rejects the spec.
- **Per-fold processing.** Engineered columns are imputed and scaled with
  statistics from each fold's training part
  (:func:`~pyhealth.autoimprove.fold_parts`), so a held-out fold never informs
  its own medians and scales.
- **Task hooks**, all optional attributes that
  :meth:`~pyhealth.autoimprove.FeatureSpace.from_task` reads when a task
  defines them (no base class change is needed):

  - ``time_key``: the sample field holding t;
  - ``feature_vocabulary()``: named code groups such as SABA;
  - ``derived_events(patient, t)`` with ``derived_event_types``: clinical
    definitions, such as exacerbation episodes, built from events before t.
    The hook is called only for the types declared in
    ``derived_event_types``; rows it returns for any other type are ignored,
    so ordinary tables are always read from the EHR.

  Tasks without them work as before.

See ``examples/autoimprove_features_mimic3.py``. It checks one hand-written
feature and measures its gain by paired cross-validation, with no search and
no LLM.

Searching features
------------------

Give the improver a FeatureSpace to search inputs as well as settings:

.. code-block:: python

    config = RunConfig.from_yaml("runs/features.yaml")  # evaluation.cv_folds and
    improver = AutoImprover(train, val, config,       # confirm.enabled set there
                            features=fs, task=task)
    result = improver.run()

- **Alternating rounds** (``search.plan: [features, features, model]``, the
  default with a FeatureSpace). Feature rounds hold the model at the
  current selection, and each agent proposes a group of specs with its
  rationale and expected direction; they run one agent after another, since
  each accepted group is the next one's reference. Model rounds hold the
  accepted features and propose configs. With one side fixed, every accepted
  change has a measured gain of its own.
- **Forward selection.** A group joins the accepted set only if its paired
  gain over the accepted set clears the lower bound. Specs that fail the
  future-blind test are refused before anything trains. A group that was
  rejected never becomes the result.
- **Proposers.**

  - :class:`~pyhealth.autoimprove.LLMProposer` sees the operator menu, the
    task card, the accepted features and the earlier groups.
  - :class:`~pyhealth.autoimprove.RandomProposer` proposes random valid
    specs. They are labelled as having no rationale, so they need a
    clinician's approval to stay.
  - :class:`~pyhealth.autoimprove.QueueProposer` tries a given ranked list
    in order, with no LLM.
- **Confirmation** (``confirm.enabled: true``). After the search, the leading
  candidates are scored again on new folds with several training seeds
  (:meth:`~pyhealth.autoimprove.AutoImprover.confirm`), and the selection must
  clear a stricter bound (``confirm.se: 2.0``). Candidates picked as the best of
  many on the same folds are partly lucky; this removes part of that luck
  before the test. The new folds reuse the training patients, so only the
  test split is untouched by the search.
- **Pruning** (:meth:`~pyhealth.autoimprove.AutoImprover.prune`). Each
  accepted group whose removal costs less than one SE is dropped, so a
  clinician reviews the shortest list. The ablation shows what each group
  added.
- **Leakage and review.** A new feature that alone predicts the outcome
  almost perfectly (``evaluation.suspicion_auc``) is held as possible leakage.
  Features with no rationale, or whose learned effect is opposite to their
  stated direction, are held back until
  :meth:`~pyhealth.autoimprove.AutoImprover.approve`.
  The test then also scores the model without them.
- ``budget.early_stop`` ends a trial after two folds when every fold so far
  trails the starting pipeline by more than that raw score margin. A trial
  stopped early is never accepted or selected, and the incumbent and pruned
  references always run every fold.

Literature knowledge
--------------------

A :class:`~pyhealth.autoimprove.KnowledgeBase` turns published evidence into
ranked, justified candidate features. It reads two kinds of source:

- **curated tables**, one row per predictor and effect, as a literature
  review records them;
- **documents** (abstracts, text files, or PubMed searches built from the
  task card alone), from which an LLM extracts records.

.. code-block:: python

    kb = KnowledgeBase(llm=ClaudeLLM())
    kb.add_table_evidence("risk_factors.csv", "Risk factor", "Effect estimate (95% CI)")
    kb.add_table_documents("references.csv", ["Title", "Abstract"], id_column="PMID")
    kb.extract(card)          # records from the documents
    kb.verify()               # the citation check
    kb.map(fs, card)          # have / build / not in data, with priors
    print(kb.gap_report())    # the "not in data" list is a ready data request
    improver = AutoImprover(..., proposer=QueueProposer(kb.ranked_specs()), features=fs)
    # or let the LLM see the published predictors, and report the literature:
    improver = AutoImprover(..., proposer=EvidenceProposer(ClaudeLLM(), kb), features=fs)
    # improver.report() saves its files first; path= saves them again with the section
    report = add_literature(improver.report(), kb, path="runs/asthma/report.html")

- **LLMs invent references, so every record is checked.** A record is kept
  only if its source is a gathered document, its quoted sentence appears in
  that document and names the predictor, and its effect size is the number
  the quote attaches to the effect type ("OR 2.4"), followed by its
  confidence interval, with matching signs. The source is set by the
  knowledge base, never by the LLM. Curated rows keep their reference
  column, which is not checked against the cited papers.
- **Directions** come from the verified effects. When sources disagree, the
  direction is ambiguous: controller use, for example, marks severity but is
  protective.
- **The literature only orders and justifies candidates.** The prior
  (strength × population match × data support) decides the order in which
  candidates are tried; the feature search decides what is kept. Specs
  from :meth:`~pyhealth.autoimprove.KnowledgeBase.ranked_specs` carry their
  citations.
- **In the search** (:class:`~pyhealth.autoimprove.EvidenceProposer`), each
  feature prompt also lists the untried published predictors with their
  definitions, directions, priors and citations, until all are tried.
  Model prompts are unchanged. A predictor counts as tried once proposed,
  accepted or adapted (same citation and the same set of selections, e.g.
  another window; a ratio of two selections adapts neither), so two
  predictors from one paper that read exactly the same events count as one. After a resumed run, earlier predictors may be listed
  again.
- **In the report** (:func:`~pyhealth.autoimprove.add_literature`), a
  *Literature* section gives the citation-check counts, the gap report and
  the published discrimination values.
- **Privacy.** The knowledge base never sees patient data. PubMed queries
  use only the task card's text, and every query is kept in ``kb.queries``.
  Mapping sees only the names of event types, groups and columns.

Code rounds, guardrails and analyses
------------------------------------

By default nothing a proposer returns is run: configs and feature specs are
data. Three settings opt in to Python the LLM writes. ``code`` rounds are a
kind of round in ``search.plan``, scored on the same leaderboard as model and
feature rounds. Guardrails and analyses are tools around the rounds: they
add no trials, but change what is selected and what later prompts know.

.. code-block:: yaml

    search:     {plan: [model, code]}
    baseline:   {model: RNN, model_params: {hidden_dim: 128}}
    proposer:   {type: llm, backend: claude}
    evaluation: {cv_folds: 5}
    analysis:   {enabled: true, every: 2}     # before rounds 1, 3, ...
    guardrails: {enabled: true, every: 2}     # after rounds 2, 4, ...
    output:     {run_dir: runs/agentic}

.. code-block:: python

    improver = AutoImprover(train, val, "runs/agentic.yaml",
                            task=task)  # its source goes into code prompts

``code`` rounds
    The LLM writes ``build_and_train(train_dataset, val_dataset, *, metric,
    seed, device, time_limit)``, returning a trained
    :class:`~pyhealth.models.BaseModel`. Any architecture, feature transforms
    (inside the model's ``forward``) and training loop are allowed. The
    prompt holds the task's source code, the batch layout of every input and
    the label, and the best code so far. The harness predicts held-out data
    itself, so a code attempt is scored exactly like a listed model, on the
    same folds and seed. After training it checks the outputs, that the
    model doesn't give every sample the same prediction, and that
    predictions don't change when the labels in the batch are shuffled (a
    model that reads the answer fails). Code attempts sit on the top rung of the
    interpretability ladder, so a listed model wins a tie.

Guardrails (``guardrails.enabled``)
    The LLM writes ``evaluate(y_true, y_prob, info)``, usually with
    :mod:`pyhealth.metrics` (the prompt lists the functions for the label
    type). Every trial keeps its out-of-fold predictions
    (``run_dir/preds/``), so the evaluation scores all of them, old and new,
    without retraining. It becomes an **active guardrail** automatically if
    it runs, is deterministic, is defined on every fold, points the way it
    says (perfect predictions beat a constant guess), varies between trials,
    would not remove more than half of the candidates, and fewer than
    ``guardrails.max`` are active. Otherwise it is kept for the report only,
    or rejected. An active guardrail removes from the candidates every trial
    clearly worse than the baseline on it, by the same fold-by-fold
    comparison the main metric uses (``guardrails.se`` paired standard
    errors). It never replaces the main metric, and the baseline always
    passes. ``evaluate_on_test`` reports each active guardrail on test.
    Guardrails need ``evaluation.cv_folds``.

Analyses (``analysis.enabled``)
    The LLM writes ``analyze(data, out)`` over the training split: sample
    columns, the label, the fold and the selection's out-of-fold prediction.
    Results leave only through ``out.table`` and ``out.value``: the harness
    computes statistics and counts distinct finite patients itself,
    withholding every cell or group under 11 patients (plus the next smallest
    when only one group would be withheld) and redacting group labels on
    withheld rows. The proposer turns the results into short findings, which
    every later prompt includes.

How generated code runs
~~~~~~~~~~~~~~~~~~~~~~~

Generated code runs in the same Python environment as the improver, in a
child process (:mod:`~pyhealth.autoimprove.utils.sandbox`):

- a static check rejects imports outside an allowlist (torch, numpy, scipy,
  sklearn, pandas, polars, pyhealth and the standard library's maths and
  collections modules), file and shell access (``open``, ``os``,
  ``torch.save``...), ``exec``-like builtins, private/dunder attributes and
  disallowed dunder method definitions; runtime ``__builtins__`` in the
  module namespace is restricted to the same safe subset;
- the child has no network (a new Linux user and network namespace where
  available, plus an unremovable ``sys.addaudithook`` and socket guard
  blocking IPv4/IPv6/DNS/HTTP on every platform including macOS, Windows and
  containers; set ``code.require_network_isolation: true`` to fail closed
  when kernel namespaces are unavailable), a minimal credential-free
  environment allowlist, a wall-clock limit (``code.timeout``,
  ``guardrails.timeout``) that terminates the whole process group, a 64 MB
  cap on files it writes and optionally a memory cap;
- its output goes to ``run_dir/logs/``, never to the LLM; only plain data and
  NumPy arrays come back over a pickle-free IPC channel, and errors reach the
  LLM without their messages (which can quote raw values).

Every piece of generated code is logged for inspection, also attempts
rejected before they ran (a failed static check, a repeat, an unknown
column): ``run_dir/generated/NNNN_<kind>.json`` holds the code, the round,
agent, strategy and rationale, its status (``scored``, ``failed``,
``rejected``, ``active``, ``ok``...), the reason and full error, and its
scores or findings; ``generated/index.json`` lists them all, one line each.
:meth:`~pyhealth.autoimprove.AutoImprover.generated_code` returns the same
records in Python, with or without a ``run_dir``:

.. code-block:: python

    for r in improver.generated_code("code"):
        print(r["number"], r["status"], r["score"], r["reason"])

This keeps a buggy proposal from crashing or stalling the search and stops
accidental file, network or credential use. It runs as your user, though,
so it is not a security boundary against deliberately hostile code: with an
LLM you don't trust, run the whole improver in a container or a job with no
access to data you would not expose. Scripts that use generated-code turns or
``search.workers > 1`` need an ``if __name__ == "__main__":`` guard.
:meth:`~pyhealth.autoimprove.AutoImprover.explain` is not available when the
selected trial is generated code.

See ``examples/autoimprove_agentic_synthetic_mimic3.py``.

Safety and data
---------------

- **By default, proposals are data, never code.** Every proposal is a JSON
  config, checked against a :class:`~pyhealth.autoimprove.SearchSpace` before
  anything runs. Unknown models are rejected, unknown arguments are dropped,
  and out-of-range numbers are clipped. Nothing the LLM writes is executed
  unless you explicitly opt in via ``search.plan: [..., code]``,
  ``guardrails.enabled: true`` or ``analysis.enabled: true``.
- **Prompts hold aggregates only.** They contain the search space, the input
  and label schema, split sizes, the training positive count and validation
  scores. They never contain patient records. Your data use agreement still
  decides whether you may send even these to an external service.
- **The test split is never used during the search.** Validation scores are
  selected on many times, so they are optimistic, especially with few
  positive samples (the improver warns below 30).
  :meth:`~pyhealth.autoimprove.AutoImprover.evaluate_on_test` retrains the
  best and the baseline configs and compares them on test. For binary labels
  it reports patient-level bootstrap intervals and a paired difference. When
  the baseline is itself the selected config it is trained once, and the
  result has only ``best`` (no ``baseline`` or ``difference``).
  ``return_predictions=True`` also returns the test predictions, for other
  metrics without training again.

Package layout
--------------

Three files at the top hold a run together:

``improver.py``
    :class:`~pyhealth.autoimprove.AutoImprover`, the one entry point: the
    loop in ``run()`` (start, then rounds of propose, score and review, then
    finish) and the public methods, each a line into the module that does
    the work.
``config.py``
    :class:`~pyhealth.autoimprove.RunConfig`: every setting, read from YAML.
``state.py``
    :class:`~pyhealth.autoimprove.state.RunState`: what a run holds (data,
    folds, trials, lessons, guardrails, findings, its store) and the steps
    that change it, such as scoring a round's proposals. The functions below
    receive it as their first argument, so none of them needs the improver.

The logic lives in three compartments below them:

``search/``: what to try next
    ``space`` (configs, the search space, rungs), ``proposers`` (who
    proposes, and what they know), ``prompts`` (the text an LLM sees, how
    replies are parsed, and the code-round contract), ``turns`` (a round:
    each agent's proposal, batched or one after another, and the analysis and
    guardrail tools around it), ``features``, ``analysis`` and ``literature``
    (published evidence).

``evaluation/``: how good an attempt is
    ``training`` (train and predict a config or generated code, score it with
    :mod:`pyhealth.metrics`, patient-grouped folds), ``selection`` (paired
    comparison with the baseline, the one-SE rule, confirming and pruning),
    ``guardrails``, ``holdout`` (the one test evaluation), ``explain``,
    ``report`` and ``records`` (``Trial``, ``ImproveResult``).

``utils/``: infrastructure both use
    ``sandbox`` (running generated code, and trials in parallel), ``llm``
    (Claude, OpenAI and Gemini clients), ``store``
    (:class:`~pyhealth.autoimprove.utils.store.RunStore`, every file under
    ``run_dir``) and ``data`` (dataset facts, errors as text).

Dependencies point one way: ``utils`` imports neither compartment;
``evaluation`` uses only the config and proposal types from ``search``;
``search`` uses only records, the selection rule, guardrail specs and report
sections from ``evaluation``; only ``improver`` imports ``state``, only the
top level imports ``config``, and only the package ``__init__`` imports
``improver``. ``tests/core/test_autoimprove_layout.py`` checks this and that
there are no import cycles.

API Reference
-------------

.. automodule:: pyhealth.autoimprove
    :members: AutoImprover, ImproveResult, Trial, PipelineConfig, SearchSpace,
        ModelSpec, Param, Proposer, LLMProposer, RandomProposer, QueueProposer,
        ProposerExhausted, ClaudeLLM, OpenAILLM, GeminiLLM,
        with_xgboost, patient_folds, run_config_cv, select_trial, paired_gain,
        check_models, describe_error, select_simplest, config_diff, Report,
        build_report, load_run, unverified_numbers, fold_parts, fit_predict,
        score_predictions, out_of_fold, chance_fold_scores, signal_check
    :show-inheritance:

.. automodule:: pyhealth.autoimprove.state
    :members: RunState

.. automodule:: pyhealth.autoimprove.config
    :members: RunConfig, SearchConfig, BudgetConfig, BaselineConfig, SpaceConfig,
        ParamConfig, ProposerConfig, EvaluationConfig, ConfirmConfig, CodeConfig,
        GuardrailConfig, AnalysisConfig, OutputConfig

.. automodule:: pyhealth.autoimprove.evaluation.explain
    :members: attributions, summarize, top_overlap

.. automodule:: pyhealth.autoimprove.search.features
    :members: FeatureSpace, FeatureSpec, EngineeredDataset, WINDOWS, BLOCKS, AGGS

.. automodule:: pyhealth.autoimprove.search.literature
    :members: KnowledgeBase, Evidence, Document, parse_effect, pubmed_query,
        EvidenceProposer, evidence_lines, literature_section, add_literature

.. automodule:: pyhealth.autoimprove.utils.sandbox
    :members: static_check, run_sandboxed, SandboxError, ContractError, warm_up

.. automodule:: pyhealth.autoimprove.search.prompts
    :members: task_context, CODE_CONTRACT, TEMPLATE

.. automodule:: pyhealth.autoimprove.evaluation.training
    :members: fit_predict_code, check_model, patient_folds, fold_parts,
        run_config_cv, score_predictions, out_of_fold

.. automodule:: pyhealth.autoimprove.evaluation.guardrails
    :members: EvaluationSpec, run_evaluations, decide, clearly_worse, failing,
        metrics_menu

.. automodule:: pyhealth.autoimprove.search.analysis
    :members: AnalysisSpec, Out, Data, sample_columns, run_analysis_job,
        format_results

.. automodule:: pyhealth.autoimprove.search.turns
    :members: play_round, propose_config, model_turn, feature_turn, before_round,
        after_round, evaluation_turn, analysis_turn, build_context

.. automodule:: pyhealth.autoimprove.evaluation.selection
    :members: paired_gain, select_trial, select_simplest

.. automodule:: pyhealth.autoimprove.utils.store
    :members: RunStore
