pyhealth.models.IIKEA
=====================

Overview
--------

II-KEA (Han et al., `No Black Boxes: Interpretable and Interactable
Predictive Healthcare with Knowledge-Enhanced Agentic Causal Discovery
<https://arxiv.org/abs/2505.16288>`_, EMNLP 2025) predicts the ICD-9
diagnosis codes of a patient's next visit with three LLM agents and no
training. Every prediction comes with a causal graph and an explanation, and
a clinician can steer the decision with a free-text comment.

1. **Candidate selection** (Eqs. 1-2, 4): the transition matrix ``A_T`` is
   counted on the training patients; ``A_T[a, b]`` is the share of visits
   with ``a`` whose next visit (or the visit itself) has ``b``. The
   candidates are the codes ``b`` with ``A_T[a, b] > epsilon`` for some
   historical code ``a`` (``epsilon = 0.01``), excluding the history.
2. **Knowledge synthesis agent** (Algorithm 1): writes a search query,
   retrieves the top ``k`` documents with any ``retriever(query, k)`` and
   summarizes each one for the patient.
3. **Causal discovery agent** (Algorithm 2): proposes a causal DAG over the
   historical and candidate codes, scores it by its log-likelihood on the
   training diagnosis matrix ``A_D`` (Eqs. 3, 5: each code is a Bernoulli
   variable given its parents, with empirical probabilities), and amends it
   from a memory of earlier graphs and their scores until it stops changing
   or ``max_iterations`` is reached.
4. **Decision-making agent** (Algorithm 3): reads the history, candidates,
   summaries, graph and optional clinician comment, and returns a JSON list
   of codes, the token ``<SEP>`` and an explanation.

Every reply is parsed defensively: codes are matched to the vocabulary with or
without dots, unknown codes are dropped, cycles in a proposed graph are
broken (:func:`~pyhealth.models.ii_kea.make_acyclic`), and a failed or
malformed step degrades instead of failing: a decision reply that fails or
names no known code keeps the transition-matrix baseline (``predicted_codes``
and ``ranking``), a causal-graph reply that fails or cannot be parsed gives a
graph without edges, a failed query or retrieval gives no knowledge, and a
failed summary drops only that document.
The LLM is any
callable ``llm(system, prompt) -> str``, such as
:class:`~pyhealth.autoimprove.utils.llm.ClaudeLLM`,
:class:`~pyhealth.autoimprove.utils.llm.OpenAILLM` (also for vLLM and other
OpenAI-compatible servers) or a plain function.

II-KEA differs from :class:`~pyhealth.models.EviCare`, the other LLM-based
next-visit predictor: EviCare needs a trained deep model to pick and order
the candidates (CCS categories), while II-KEA is training-free, picks ICD-9
candidates from transition counts and adds retrieved knowledge and an
explicit causal graph to each prediction.

Usage
-----

The samples come from
:class:`~pyhealth.tasks.NextVisitDiagnosisPredictionMIMIC3` or
:class:`~pyhealth.tasks.NextVisitDiagnosisPredictionMIMIC4` with
``sample_mode="last"``, the paper's setting (one sample per patient: all
admissions but the last as history, the last as label).

.. code-block:: python

   samples = mimic3.set_task(NextVisitDiagnosisPredictionMIMIC3())
   train, val, test = split_by_patient(samples, [0.8, 0.1, 0.1])
   model = IIKEA(samples, retriever=my_retriever, code_names=icd9_names)
   model.fit(train)                          # A_T and A_D, training only
   baseline = model.predict(test)            # transition ranking, no LLM
   # Credentialed MIMIC records must stay on this machine: serve the LLM
   # locally (here vLLM's OpenAI-compatible server), not a hosted API.
   llm = OpenAILLM(model="Qwen/Qwen3-8B", base_url="http://localhost:8000/v1")
   iikea = model.predict(test, llm=llm)
   model.evaluate(iikea, ks=(10, 20))        # w-F1, R@10, R@20

   # Interaction: rerun one patient with a clinician comment.
   model.predict_history(["4019", "25000"], llm=llm,
                         clinician_comment="Focus on renal outcomes.")

:meth:`~pyhealth.models.IIKEA.forward` returns the transition scores of every
label code, so the model also works as a non-LLM baseline with PyHealth's
usual evaluation code. See ``examples/diagnosis_prediction/ii_kea_mimic3.py``
for the full pipeline, including an offline fake-LLM mode.

.. warning::

   The PhysioNet credentialed data use agreement does not allow sending MIMIC
   records to third-party online services, and every LLM call includes the
   patient's diagnosis codes. Use a model served on your own machine for
   credentialed data. The example script enforces this: with ``--root`` it
   only calls ``localhost`` endpoints unless ``--allow-remote-llm`` is given
   for data you may share.

Metrics follow the paper: ``w-F1`` is the support-weighted F1 of the decision
agent's code set over the code vocabulary, and ``R@k`` is the mean share of
true codes in the top ``k`` of the ranking (LLM codes first, then the
transition ranking).
They equal ``f1_weighted`` and ``recall@k`` of
:func:`~pyhealth.metrics.multilabel_metrics_fn` on in-vocabulary codes (a test
checks this); the local versions take code lists, as the agents return sets
and partial rankings of codes rather than a probability per label. Converting
them to multi-hot arrays would need a made-up score for every code the LLM
did not rank, and would drop true codes outside the label vocabulary, which
``R@k`` counts as misses.

.. note::

   **Differences from the paper and the official code**
   (`github.com/hanxiaoxue114/II-KEA_HealthcareAgent
   <https://github.com/hanxiaoxue114/II-KEA_HealthcareAgent>`_):

   - The official repository has no license file, so this is an independent
     re-implementation. The method follows the paper; the official code was
     read only to check how the counts of Eqs. 1-2 are implemented (the
     transition rule of :func:`~pyhealth.models.ii_kea.transition_matrix`).
     No code or prompt text was copied; the prompts are paraphrased from the
     paper's templates.
   - The knowledge base is pluggable: the paper searches Wikipedia pages of
     ICD-9 diseases with Sentence-BERT and ChromaDB, which needs scraping
     and is not bundled. Pass any ``retriever(query, k)``;
     :class:`~pyhealth.models.KeywordRetriever` is a small dependency-free
     stand-in for demos. Without a retriever the knowledge agent is skipped
     (the paper's ablation without external knowledge).
   - The agents see and return ICD-9 codes, with names from ``code_names``
     when given, rather than disease names only, so replies map back to the
     label vocabulary without fuzzy matching.
   - Candidates are ranked by their transition score and capped at
     ``max_candidates`` (default 50) to bound the prompt; the paper keeps all
     codes above ``epsilon``. Set ``max_candidates=None`` for that.
   - The decision agent may also predict historical codes, since MIMIC
     next-visit labels often repeat them.
   - Graphs are made acyclic before scoring, and the returned graph is the
     highest-scoring graph of the loop (the earliest one on ties), since the
     unpenalised likelihood does not always favour the last amendment.
   - The paper's numbers are not reproduced here (no credentialed MIMIC data
     were available while writing it).

API
---

.. autoclass:: pyhealth.models.IIKEA
    :members:
    :undoc-members:
    :show-inheritance:

.. autoclass:: pyhealth.models.IIKEAPrediction

.. autoclass:: pyhealth.models.KeywordRetriever
    :members:

.. autofunction:: pyhealth.models.ii_kea.transition_matrix

.. autofunction:: pyhealth.models.ii_kea.diagnosis_matrix

.. autofunction:: pyhealth.models.ii_kea.transition_scores

.. autofunction:: pyhealth.models.ii_kea.select_candidates

.. autofunction:: pyhealth.models.ii_kea.dag_log_likelihood

.. autofunction:: pyhealth.models.ii_kea.parse_dag

.. autofunction:: pyhealth.models.ii_kea.make_acyclic

.. autofunction:: pyhealth.models.ii_kea.parse_decision

.. autofunction:: pyhealth.models.ii_kea.merge_ranking

.. autofunction:: pyhealth.models.ii_kea.recall_at_k

.. autofunction:: pyhealth.models.ii_kea.weighted_f1

.. autodata:: pyhealth.models.ii_kea.SYSTEM_PROMPT
