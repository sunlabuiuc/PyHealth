"""II-KEA: knowledge-enhanced agentic causal discovery for diagnosis prediction.

Contributor: Patthamon Charaschimpleekul (GitHub: PatthamonCharaschimpleekul)

Paper: Xiaoxue Han, Pengfei Hu, Chang Lu, Jun-En Ding, Feng Liu, Yue Ning.
"No Black Boxes: Interpretable and Interactable Predictive Healthcare with
Knowledge-Enhanced Agentic Causal Discovery." EMNLP 2025.
https://arxiv.org/abs/2505.16288

Official code: https://github.com/hanxiaoxue114/II-KEA_HealthcareAgent (no
license file). This is an independent re-implementation: the method follows
the paper, and the official code was read only to check how the paper's
counts are implemented (the transition rule in :func:`transition_matrix`).
No code or prompt text was copied from it; the prompts are paraphrased from
the paper's prompt templates.

Description:
    II-KEA predicts the ICD-9 diagnosis codes of a patient's next visit with
    three cooperating LLM agents and no training:

    1. Candidate selection (paper Eqs. 1-2, 4): a disease transition matrix
       ``A_T`` is counted from the training patients' visit sequences, and
       the candidates are the codes ``b`` with ``A_T[a, b] > threshold`` for
       some historical code ``a``.
    2. Knowledge synthesis agent (Algorithm 1): writes a search query,
       retrieves documents with any ``retriever(query, k)`` callable and
       summarizes each one for the patient ("reasoning in documents").
    3. Causal discovery agent (Algorithm 2): proposes a causal DAG over the
       historical and candidate codes, scores it by its log-likelihood on
       the training diagnosis matrix ``A_D`` (Eqs. 3, 5) and amends it from
       a memory of earlier graphs and scores until it stops changing.
    4. Decision-making agent (Algorithm 3): reads everything (plus an
       optional clinician comment) and returns a ranked list of codes and an
       explanation.

    The LLM is any callable ``llm(system, prompt) -> str``, such as
    :class:`~pyhealth.autoimprove.utils.llm.ClaudeLLM` or
    :class:`~pyhealth.autoimprove.utils.llm.OpenAILLM`. Every reply is parsed
    defensively, so a prediction always exists: a failed or malformed
    decision reply keeps the transition baseline (``predicted_codes`` and
    ``ranking``), a failed or malformed causal-graph reply gives a graph
    without edges, a failed query or retrieval gives no knowledge, and a
    failed summary drops only that document.
"""

import json
import logging
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import numpy as np
import torch

from ..datasets import SampleDataset, get_dataloader
from .base_model import BaseModel

logger = logging.getLogger(__name__)

LLM = Callable[[str, str], str]
Retriever = Callable[[str, int], Sequence[str]]
DAG = dict[str, list[str]]

SYSTEM_PROMPT = (
    "You are a careful clinical reasoning assistant. You work with a "
    "patient's ICD-9 diagnosis history to explain and predict future "
    "diagnoses. Follow the requested output format exactly."
)
"""System prompt sent with every II-KEA request."""

SEP_TOKEN = "<SEP>"
"""Separates the code list from the explanation in the decision reply."""

_PAD_TOKENS = {"<pad>", "<unk>"}


# ---------------------------------------------------------------------------
# Codes
# ---------------------------------------------------------------------------


def normalize_code(code: Any) -> str:
    """Returns an ICD-9 code without dots or surrounding spaces, upper case.

    MIMIC stores ICD-9 codes without the dot, while LLMs usually write it.

    Args:
        code: A code such as ``"401.9"`` or ``" v45.81 "``.

    Returns:
        The normalized code, for example ``"4019"`` or ``"V4581"``.

    Examples:
        >>> normalize_code("401.9")
        '4019'
        >>> normalize_code(" v45.81 ")
        'V4581'
    """
    return str(code).replace(".", "").strip().upper()


def _label(code: str, code_names: Mapping[str, str]) -> str:
    """Formats a code for a prompt as ``code (name)`` when a name is known."""
    name = code_names.get(code)
    return f"{code} ({name})" if name else code


# ---------------------------------------------------------------------------
# Observational matrices (paper Eqs. 1-5)
# ---------------------------------------------------------------------------


def transition_matrix(
    visit_sequences: Iterable[Sequence[Sequence[str]]], codes: Sequence[str]
) -> np.ndarray:
    """Counts the disease transition probability matrix ``A_T`` (Eqs. 1-2).

    For every pair of consecutive visits ``(D_i, D_{i+1})`` of a patient and
    every code ``a`` in ``D_i``, the denominator of row ``a`` grows by one
    and ``N_ab`` grows by one for every ``b`` in ``D_i`` or ``D_{i+1}``. This
    reading of Eqs. 1-2 matches the official implementation, which was
    consulted for it (see the module docstring on provenance). Hence
    ``A_T[a, b]`` is the share of ``a``'s visits
    that are followed by (or share the visit with) ``b``, and
    ``A_T[a, a] = 1`` for every code with a next visit.

    Args:
        visit_sequences: One sequence of visits per patient, oldest first;
            each visit is a list of codes.
        codes: The code vocabulary (row and column order).

    Returns:
        A ``(len(codes), len(codes))`` float array.

    Examples:
        >>> a_t = transition_matrix([[["A"], ["B"]], [["A"], ["A", "C"]]],
        ...                         ["A", "B", "C"])
        >>> a_t[0].tolist()
        [1.0, 0.5, 0.5]
    """
    index = {c: i for i, c in enumerate(codes)}
    counts = np.zeros((len(codes), len(codes)), dtype=np.float64)
    totals = np.zeros(len(codes), dtype=np.float64)
    for visits in visit_sequences:
        for current, following in pairwise(visits):
            rows = sorted({index[c] for c in current if c in index})
            cols = sorted({index[c] for c in (*current, *following) if c in index})
            if not rows:
                continue
            totals[rows] += 1
            counts[np.ix_(rows, cols)] += 1
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(totals[:, None] > 0, counts / totals[:, None], 0.0)


def diagnosis_matrix(
    visit_sequences: Iterable[Sequence[Sequence[str]]], codes: Sequence[str]
) -> np.ndarray:
    """Builds the binary patient-by-code diagnosis matrix ``A_D`` (Eq. 3).

    ``A_D[p, a] = 1`` if patient ``p`` has code ``a`` in any revisit (every
    visit but the first), as in the paper.

    Args:
        visit_sequences: One sequence of visits per patient, oldest first.
        codes: The code vocabulary (column order).

    Returns:
        A ``(n_patients, len(codes))`` int8 array.

    Examples:
        >>> diagnosis_matrix([[["A"], ["B"]], [["A"], ["A", "C"]]],
        ...                  ["A", "B", "C"]).tolist()
        [[0, 1, 0], [1, 0, 1]]
    """
    index = {c: i for i, c in enumerate(codes)}
    rows = []
    for visits in visit_sequences:
        row = np.zeros(len(codes), dtype=np.int8)
        for visit in visits[1:]:
            for code in visit:
                if code in index:
                    row[index[code]] = 1
        rows.append(row)
    if not rows:
        return np.zeros((0, len(codes)), dtype=np.int8)
    return np.stack(rows)


def transition_scores(
    history: Iterable[str], a_t: np.ndarray, index: Mapping[str, int]
) -> np.ndarray:
    """Scores every code by ``max_{a in history} A_T[a, code]``.

    Args:
        history: The patient's historical codes.
        a_t: The transition matrix from :func:`transition_matrix`.
        index: Code -> row of ``a_t``.

    Returns:
        A float array with one score per code (zeros for an unknown history).

    Examples:
        >>> transition_scores(["A"], np.array([[1.0, 0.4], [0.0, 1.0]]),
        ...                   {"A": 0, "B": 1}).tolist()
        [1.0, 0.4]
    """
    rows = [index[c] for c in dict.fromkeys(history) if c in index]
    if not rows:
        return np.zeros(a_t.shape[1], dtype=np.float64)
    return a_t[rows].max(axis=0)


def select_candidates(
    history: Sequence[str],
    scores: np.ndarray,
    codes: Sequence[str],
    threshold: float = 0.01,
    max_candidates: int | None = None,
) -> list[str]:
    """Selects the candidate future diseases ``S_p`` (Eq. 4).

    A code is a candidate if its transition score is above ``threshold`` and
    it is not in the history. Candidates are sorted by score (then code), so
    ``max_candidates`` keeps the most likely ones.

    Args:
        history: The patient's historical codes.
        scores: Per-code scores from :func:`transition_scores`.
        codes: The code vocabulary, aligned with ``scores``.
        threshold: The ``epsilon`` of Eq. 4. Default 0.01, as in the paper.
        max_candidates: Keep at most this many. Default None (all).

    Returns:
        The candidate codes, best first.

    Examples:
        >>> select_candidates(["A"], np.array([1.0, 0.2, 0.5, 0.0]),
        ...                   ["A", "B", "C", "D"])
        ['C', 'B']
    """
    seen = set(history)
    order = sorted(
        (j for j in range(len(codes)) if scores[j] > threshold),
        key=lambda j: (-scores[j], codes[j]),
    )
    candidates = [codes[j] for j in order if codes[j] not in seen]
    if max_candidates is not None:
        candidates = candidates[:max_candidates]
    return candidates


def dag_log_likelihood(
    dag: Mapping[str, Sequence[str]], a_d: np.ndarray, index: Mapping[str, int]
) -> float:
    """Scores a causal graph by its log-likelihood on ``A_D`` (Eq. 5).

    Every node is a Bernoulli variable whose probability given each
    configuration of its parents is the empirical (maximum likelihood)
    frequency in ``A_D``. Nodes without parents use their marginal.
    Probabilities are clipped to ``[1e-9, 1 - 1e-9]``. Nodes that are not in
    ``index`` are ignored.

    Args:
        dag: Node -> parent nodes.
        a_d: The diagnosis matrix from :func:`diagnosis_matrix`.
        index: Code -> column of ``a_d``.

    Returns:
        The total log-likelihood (0.0 if ``a_d`` has no rows).

    Examples:
        >>> a_d = np.array([[1, 1], [0, 0], [1, 1], [0, 1]], dtype=np.int8)
        >>> index = {"A": 0, "B": 1}
        >>> round(dag_log_likelihood({"A": [], "B": ["A"]}, a_d, index), 3)
        -4.159
    """
    if a_d.shape[0] == 0:
        return 0.0
    total = 0.0
    for node, parents in dag.items():
        if node not in index:
            continue
        x = a_d[:, index[node]].astype(np.float64)
        parent_cols = sorted({index[p] for p in parents if p in index and p != node})
        if parent_cols:
            _, groups = np.unique(a_d[:, parent_cols], axis=0, return_inverse=True)
            groups = groups.reshape(-1)
            p = np.bincount(groups, weights=x) / np.bincount(groups)
            p = p[groups]
        else:
            p = np.full_like(x, x.mean())
        p = np.clip(p, 1e-9, 1 - 1e-9)
        total += float(np.sum(x * np.log(p) + (1 - x) * np.log(1 - p)))
    return total


# ---------------------------------------------------------------------------
# Parsing LLM replies
# ---------------------------------------------------------------------------

_THINK = re.compile(r"<think>.*?(</think>|$)", re.IGNORECASE | re.DOTALL)
_CODE = re.compile(r"\b([EV]?\d{1,5}(?:\.\d{1,2})?)\b", re.IGNORECASE)


def _strip_reply(reply: str) -> str:
    """Drops reasoning blocks (``<think>...</think>``) from a reply."""
    return _THINK.sub("", reply or "").strip()


def _first_json(text: str, opener: str, closer: str) -> Any:
    """Returns the first JSON value delimited by ``opener``/``closer``, or None."""
    start = text.find(opener)
    while start != -1:
        depth = 0
        for end in range(start, len(text)):
            if text[end] == opener:
                depth += 1
            elif text[end] == closer:
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : end + 1])
                    except json.JSONDecodeError:
                        break
        start = text.find(opener, start + 1)
    return None


def _match_code(item: Any, valid: Mapping[str, str]) -> str | None:
    """Maps an LLM item (``"401.9"``, ``"4019 (HTN)"``...) to a valid code."""
    text = str(item).strip()
    code = normalize_code(text)
    if code in valid:
        return valid[code]
    for found in _CODE.findall(text):
        code = normalize_code(found)
        if code in valid:
            return valid[code]
    return None


def make_acyclic(dag: Mapping[str, Sequence[str]]) -> DAG:
    """Removes self-loops and the edges that close a cycle.

    Edges are added in the given order (nodes, then their parents) and an
    edge is skipped if its child is already an ancestor of the parent.

    Args:
        dag: Node -> parent nodes, possibly cyclic.

    Returns:
        An acyclic copy with every node of ``dag`` as a key.

    Examples:
        >>> make_acyclic({"A": ["B"], "B": ["A"], "C": ["C"]})
        {'A': ['B'], 'B': [], 'C': []}
    """
    result: DAG = {node: [] for node in dag}

    def is_ancestor(node: str, target: str) -> bool:
        stack, seen = [target], set()
        while stack:
            current = stack.pop()
            if current == node:
                return True
            if current not in seen:
                seen.add(current)
                stack.extend(result.get(current, []))
        return False

    for child, parents in dag.items():
        for parent in parents:
            if parent == child or parent in result[child]:
                continue
            # parent -> child closes a cycle if child is an ancestor of parent.
            if is_ancestor(child, parent):
                continue
            result.setdefault(parent, [])
            result[child].append(parent)
    return result


def parse_dag(reply: str, nodes: Sequence[str]) -> DAG | None:
    """Parses a causal graph from an LLM reply.

    The reply must contain a JSON object ``{node: [parent, ...]}``. Keys and
    parents are matched to ``nodes`` (dots, case and an appended name are
    tolerated); unknown entries are dropped, missing nodes get no parents,
    and cycles are broken with :func:`make_acyclic`.

    Args:
        reply: The LLM reply.
        nodes: The allowed node codes.

    Returns:
        The graph over exactly ``nodes``, or None if no JSON object is found.

    Examples:
        >>> parse_dag('```json\\n{"401.9": [], "428.0": ["401.9"]}\\n```',
        ...           ["4019", "4280", "5849"])
        {'4019': [], '4280': ['4019'], '5849': []}
    """
    data = _first_json(_strip_reply(reply), "{", "}")
    if not isinstance(data, dict):
        return None
    valid = {normalize_code(n): n for n in nodes}
    dag: DAG = {node: [] for node in nodes}
    for key, parents in data.items():
        child = _match_code(key, valid)
        if child is None:
            continue
        if isinstance(parents, str):
            parents = [parents]
        if not isinstance(parents, list):
            continue
        for item in parents:
            parent = _match_code(item, valid)
            if parent is not None and parent not in dag[child]:
                dag[child].append(parent)
    return make_acyclic(dag)


def dags_equal(
    first: Mapping[str, Sequence[str]], second: Mapping[str, Sequence[str]]
) -> bool:
    """Returns True if two graphs have the same nodes and parent sets.

    Examples:
        >>> dags_equal({"A": ["B", "C"]}, {"A": ["C", "B"]})
        True
    """
    if set(first) != set(second):
        return False
    return all(set(first[n]) == set(second[n]) for n in first)


def parse_decision(reply: str, codes: Sequence[str]) -> tuple[list[str], str]:
    """Parses the decision-making agent's reply.

    The expected reply is a JSON list of ICD-9 codes, then :data:`SEP_TOKEN`,
    then an explanation. Codes are matched to the vocabulary (dots and case
    are ignored) and duplicates dropped; without a JSON list, codes are read
    from the text before the separator.

    Args:
        reply: The LLM reply.
        codes: The allowed codes.

    Returns:
        ``(predicted_codes, explanation)``, codes in the LLM's order.

    Examples:
        >>> parse_decision('["428.0", "999.9", "4280"] <SEP> Because...',
        ...                ["4280", "5849"])
        (['4280'], 'Because...')
    """
    text = _strip_reply(reply)
    head, _, explanation = text.partition(SEP_TOKEN)
    valid = {normalize_code(c): c for c in codes}
    items = _first_json(head, "[", "]")
    if not isinstance(items, list):
        items = _CODE.findall(head)
    predicted: list[str] = []
    for item in items:
        code = _match_code(item, valid)
        if code is not None and code not in predicted:
            predicted.append(code)
    return predicted, explanation.strip()


def merge_ranking(predicted: Sequence[str], fallback: Sequence[str]) -> list[str]:
    """Puts the LLM's codes first, then the remaining fallback codes.

    Examples:
        >>> merge_ranking(["B"], ["A", "B", "C"])
        ['B', 'A', 'C']
    """
    ranking = list(dict.fromkeys(predicted))
    chosen = set(ranking)
    ranking.extend(c for c in fallback if c not in chosen)
    return ranking


# ---------------------------------------------------------------------------
# Prompts (paraphrased from the paper's prompt templates)
# ---------------------------------------------------------------------------


def _code_list(codes: Sequence[str], code_names: Mapping[str, str]) -> str:
    return "\n".join(f"- {_label(c, code_names)}" for c in codes) or "- (none)"


def query_prompt(
    history: Sequence[str],
    candidates: Sequence[str],
    code_names: Mapping[str, str],
    knowledge_description: str,
) -> str:
    """Asks the knowledge synthesis agent for a search query (Algorithm 1).

    Examples:
        >>> "Diagnosis history" in query_prompt(["4019"], ["4280"], {}, "Wiki.")
        True
    """
    return (
        "Write one search query that retrieves the medical background most "
        "useful for reasoning about how this patient's conditions may lead "
        "to the candidate diseases.\n\n"
        f"Diagnosis history:\n{_code_list(history, code_names)}\n\n"
        f"Candidate diseases:\n{_code_list(candidates, code_names)}\n\n"
        f"About the knowledge base: {knowledge_description}\n\n"
        "Reply with the query text only."
    )


def summary_prompt(
    document: str,
    history: Sequence[str],
    candidates: Sequence[str],
    code_names: Mapping[str, str],
) -> str:
    """Asks for a patient-focused summary of one document (Algorithm 1).

    Examples:
        >>> "Document:" in summary_prompt("Text.", ["4019"], ["4280"], {})
        True
    """
    return (
        "Summarize the document below for this patient. Keep only what bears "
        "on the diagnosis history or the candidate diseases, drop repetition "
        "and keep the key facts clear and well organized.\n\n"
        f"Diagnosis history:\n{_code_list(history, code_names)}\n\n"
        f"Candidate diseases:\n{_code_list(candidates, code_names)}\n\n"
        f"Document:\n{document}"
    )


def _dag_format(nodes: Sequence[str]) -> str:
    example = {nodes[0]: nodes[1:2]} if len(nodes) > 1 else {nodes[0]: []}
    return (
        "Reply with one JSON object whose keys are ALL of the codes below and "
        "whose values are lists of the codes that cause the key (its parents). "
        "Use codes only, no names. The graph must be acyclic. Example: "
        f"{json.dumps(example)}"
    )


def hypothesis_prompt(
    nodes: Sequence[str], code_names: Mapping[str, str], knowledge: Sequence[str]
) -> str:
    """Asks for an initial causal graph over the nodes (Algorithm 2, step 1).

    Examples:
        >>> "acyclic" in hypothesis_prompt(["4019", "4280"], {}, [])
        True
    """
    background = "\n\n".join(knowledge) or "(no retrieved knowledge)"
    return (
        "Propose a directed acyclic graph of the causal relations between the "
        "diseases below, using the background knowledge and your medical "
        "reasoning. Only add an edge A -> B if A can plausibly cause or "
        "precipitate B.\n\n"
        f"Diseases:\n{_code_list(nodes, code_names)}\n\n"
        f"Background knowledge:\n{background}\n\n"
        f"{_dag_format(nodes)}"
    )


def amendment_prompt(
    nodes: Sequence[str],
    code_names: Mapping[str, str],
    memory: Sequence[tuple[DAG, float]],
) -> str:
    """Asks for a revised graph given earlier graphs and scores (step 4).

    Examples:
        >>> "log-likelihood" in amendment_prompt(["4019"], {}, [({"4019": []}, -1.0)])
        True
    """
    history = json.dumps(
        [{"graph": dag, "log_likelihood": round(score, 4)} for dag, score in memory],
        indent=1,
    )
    return (
        "Below are the causal graphs proposed so far for these diseases, each "
        "with its log-likelihood on observed patient data (higher fits the "
        "data better). Revise the latest graph: consider which edges to add, "
        "which to remove and which to reverse, keeping the graph medically "
        "plausible.\n\n"
        f"Diseases:\n{_code_list(nodes, code_names)}\n\n"
        f"Memory:\n{history}\n\n"
        f"{_dag_format(nodes)}"
    )


def decision_prompt(
    history: Sequence[str],
    candidates: Sequence[str],
    code_names: Mapping[str, str],
    knowledge: Sequence[str],
    causal_graph: Mapping[str, Sequence[str]],
    clinician_comment: str | None = None,
) -> str:
    """Asks for the final prediction and explanation (Algorithm 3).

    Examples:
        >>> SEP_TOKEN in decision_prompt(["4019"], ["4280"], {}, [], {})
        True
    """
    background = "\n\n".join(knowledge) or "(no retrieved knowledge)"
    comment = clinician_comment.strip() if clinician_comment else "(none)"
    return (
        "Predict the ICD-9 diagnosis codes this patient is likely to receive "
        "at the next hospital visit, using the diagnosis history, the "
        "candidate diseases, the background knowledge and the causal graph. "
        "Diseases from the history may recur.\n\n"
        f"Diagnosis history:\n{_code_list(history, code_names)}\n\n"
        f"Candidate diseases:\n{_code_list(candidates, code_names)}\n\n"
        f"Background knowledge:\n{background}\n\n"
        f"Causal graph (code -> its causes):\n{json.dumps(causal_graph)}\n\n"
        f"Clinician comment: {comment}\n\n"
        "Output format: first a JSON list of ICD-9 codes, most likely first; "
        f"then the token {SEP_TOKEN}; then a short explanation of the causal "
        "reasoning behind the prediction. Example:\n"
        f'["4019", "4280"]\n{SEP_TOKEN}\nThe patient\'s hypertension ...'
    )


# ---------------------------------------------------------------------------
# A small dependency-free retriever for demos and tests
# ---------------------------------------------------------------------------


class KeywordRetriever:
    """Ranks documents by word overlap with the query.

    A dependency-free stand-in for the paper's Sentence-BERT + ChromaDB
    search over Wikipedia, for demos and tests. Any callable
    ``retriever(query, k) -> list[str]`` can be used instead.

    Args:
        documents: The knowledge base, one string per document.

    Examples:
        >>> retriever = KeywordRetriever(["Hypertension damages the heart.",
        ...                               "Fractures heal in weeks."])
        >>> retriever("heart failure after hypertension", 1)
        ['Hypertension damages the heart.']
    """

    _WORD = re.compile(r"[a-z0-9]+")

    def __init__(self, documents: Sequence[str]) -> None:
        self.documents = list(documents)
        self._words = [set(self._WORD.findall(d.lower())) for d in self.documents]

    def __call__(self, query: str, k: int) -> list[str]:
        """Returns the ``k`` documents sharing the most words with ``query``."""
        words = set(self._WORD.findall(query.lower()))
        scored = [(len(words & w), -i) for i, w in enumerate(self._words)]
        best = sorted(scored, reverse=True)[:k]
        return [self.documents[-i] for score, i in best if score > 0]


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------


@dataclass
class IIKEAPrediction:
    """The result of :meth:`IIKEA.predict` for one sample.

    Attributes:
        patient_id: The patient.
        history: The historical codes (all history visits, first occurrence
            order).
        candidates: The candidate diseases shown to the agents.
        ranking: LLM-predicted codes first, then the transition ranking.
        predicted_codes: The decision agent's codes. The transition baseline
            set without an LLM, or when the decision reply fails or names no
            known code.
        targets: The true codes, if the sample has labels.
        knowledge: The knowledge summaries.
        causal_graph: The chosen causal graph (code -> causes): the
            highest-scoring graph of the loop, the earliest one on ties.
        graph_scores: The log-likelihood of each scored graph, in order.
        explanation: The decision agent's explanation.
        n_llm_calls: The number of LLM calls made.
        error: The first LLM error (``"Type: message"``), if any.

    Examples:
        >>> IIKEAPrediction("p1", ["4019"], ["4280"], ["4280"], []).n_llm_calls
        0
    """

    patient_id: Any
    history: list[str]
    candidates: list[str]
    ranking: list[str]
    predicted_codes: list[str]
    targets: list[str] = field(default_factory=list)
    knowledge: list[str] = field(default_factory=list)
    causal_graph: DAG = field(default_factory=dict)
    graph_scores: list[float] = field(default_factory=list)
    explanation: str = ""
    n_llm_calls: int = 0
    error: str | None = None


class IIKEA(BaseModel):
    """II-KEA: interpretable, interactable LLM agents for diagnosis prediction.

    A training-free model for next-visit diagnosis prediction. After
    :meth:`fit` counts ``A_T`` and ``A_D`` on the training samples,
    :meth:`predict` runs the knowledge synthesis, causal discovery and
    decision-making agents for every sample, and :meth:`evaluate` computes
    weighted F1 and recall@k as in the paper. :meth:`forward` returns the
    transition matrix scores, so the model also works as a non-LLM baseline
    in PyHealth's usual evaluation code.

    The dataset should come from
    :class:`~pyhealth.tasks.NextVisitDiagnosisPredictionMIMIC3` or
    :class:`~pyhealth.tasks.NextVisitDiagnosisPredictionMIMIC4` with
    ``sample_mode="last"`` (the paper's setting): one nested-sequence
    feature of history visits and one multilabel output of next-visit codes.

    Args:
        dataset: The sample dataset.
        feature_key: The nested-sequence feature with the history visits.
            Default None (the first feature).
        threshold: The candidate threshold ``epsilon`` of Eq. 4. Default 0.01.
        max_candidates: Keep at most this many candidates (best transition
            scores first). Default 50, to bound the prompt; None keeps all.
        max_iterations: Maximum number of graph amendments. Default 5.
        top_k_docs: Documents retrieved per patient. Default 5.
        retriever: Any ``retriever(query, k) -> list[str]``. Default None
            skips the knowledge synthesis agent (the paper's ablation without
            external knowledge).
        knowledge_description: A sentence describing the knowledge base for
            the query prompt.
        code_names: ICD-9 code -> name, shown next to the codes in prompts.
        baseline_threshold: Without an LLM, ``predicted_codes`` holds the
            codes whose transition score reaches this value. Default 0.5.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models import IIKEA
        >>> samples = [
        ...     {"patient_id": "p1", "conditions": [["4019"]],
        ...      "next_conditions": ["4019", "4280"]},
        ...     {"patient_id": "p2", "conditions": [["4019"], ["25000"]],
        ...      "next_conditions": ["5849"]},
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"conditions": "nested_sequence"},
        ...     output_schema={"next_conditions": "multilabel"},
        ... )
        >>> model = IIKEA(dataset)
        >>> model.fit(dataset)
        >>> def fake_llm(system, prompt):
        ...     if "Output format" in prompt:
        ...         return '["428.0"] <SEP> Hypertension can cause heart failure.'
        ...     return '{"4280": ["4019"]}'
        >>> predictions = model.predict(dataset, llm=fake_llm)
        >>> predictions[0].predicted_codes
        ['4280']
        >>> sorted(model.evaluate(predictions, ks=(1,)))
        ['R@1', 'w-F1']
    """

    def __init__(
        self,
        dataset: SampleDataset,
        feature_key: str | None = None,
        threshold: float = 0.01,
        max_candidates: int | None = 50,
        max_iterations: int = 5,
        top_k_docs: int = 5,
        retriever: Retriever | None = None,
        knowledge_description: str = (
            "medical encyclopedia articles about diseases: causes, symptoms, "
            "complications and treatment."
        ),
        code_names: Mapping[str, str] | None = None,
        baseline_threshold: float = 0.5,
    ) -> None:
        super().__init__(dataset=dataset)
        if len(self.label_keys) != 1 or self.mode != "multilabel":
            raise ValueError("IIKEA needs exactly one 'multilabel' output.")
        if not 0 <= threshold < 1:
            raise ValueError(f"threshold must be in [0, 1), got {threshold}.")
        if max_candidates is not None and max_candidates < 1:
            raise ValueError(f"max_candidates must be positive, got {max_candidates}.")
        if max_iterations < 0:
            raise ValueError(f"max_iterations must be >= 0, got {max_iterations}.")
        if top_k_docs < 1:
            raise ValueError(f"top_k_docs must be positive, got {top_k_docs}.")
        self.feature_key = feature_key or self.feature_keys[0]
        if self.feature_key not in self.feature_keys:
            raise ValueError(f"Unknown feature_key {self.feature_key!r}.")
        processor = dataset.input_processors[self.feature_key]
        vocab = getattr(processor, "code_vocab", None)
        if vocab is None:
            raise ValueError(
                f"Feature {self.feature_key!r} must be a 'nested_sequence' of codes."
            )
        self._feature_codes = {i: str(c) for c, i in vocab.items()}
        self.label_key = self.label_keys[0]
        label_vocab = self.label_processor.label_vocab
        self.label_codes = [
            str(c) for c, _ in sorted(label_vocab.items(), key=lambda x: x[1])
        ]
        self.threshold = threshold
        self.max_candidates = max_candidates
        self.max_iterations = max_iterations
        self.top_k_docs = top_k_docs
        self.retriever = retriever
        self.knowledge_description = knowledge_description
        self.code_names = {normalize_code(k): v for k, v in (code_names or {}).items()}
        self.baseline_threshold = baseline_threshold
        self.codes: list[str] = []
        self.code_index: dict[str, int] = {}
        self.a_t: np.ndarray | None = None
        self.a_d: np.ndarray | None = None

    # -- data helpers -------------------------------------------------------

    def _decode_visits(self, value: Any) -> list[list[list[str]]]:
        """Turns a batch of nested code indices (or code lists) into codes."""
        if isinstance(value, torch.Tensor):
            batch = []
            for sample in value.tolist():
                visits = []
                for visit in sample:
                    codes = [self._feature_codes.get(int(i), "<unk>") for i in visit]
                    codes = [c for c in codes if c not in _PAD_TOKENS]
                    if codes:
                        visits.append(list(dict.fromkeys(codes)))
                batch.append(visits)
            return batch
        return [[[str(c) for c in visit] for visit in sample] for sample in value]

    def _decode_labels(self, value: Any) -> list[list[str]]:
        """Turns a batch of multi-hot labels (or code lists) into codes."""
        if isinstance(value, torch.Tensor):
            rows = value.detach().cpu().numpy()
            return [[self.label_codes[j] for j in np.flatnonzero(r)] for r in rows]
        return [[str(c) for c in codes] for codes in value]

    def _iter_samples(
        self, dataset: SampleDataset, batch_size: int
    ) -> Iterable[tuple[Any, list[list[str]], list[str] | None]]:
        """Yields ``(patient_id, history_visits, targets)`` per sample."""
        for batch in get_dataloader(dataset, batch_size=batch_size, shuffle=False):
            histories = self._decode_visits(batch[self.feature_key])
            targets = (
                self._decode_labels(batch[self.label_key])
                if self.label_key in batch
                else [None] * len(histories)
            )
            ids = batch.get("patient_id", [None] * len(histories))
            yield from zip(ids, histories, targets)

    # -- fitting --------------------------------------------------------------

    def fit(
        self,
        train: SampleDataset | Iterable[Sequence[Sequence[str]]],
        batch_size: int = 256,
    ) -> None:
        """Counts ``A_T`` and ``A_D`` on the training patients (Eqs. 1-3).

        Use training samples only, so that test labels do not leak into the
        candidates or the graph scores.

        Args:
            train: The training samples (each one gives the visit sequence
                history + next visit) or, directly, one visit sequence per
                patient (a list of visits, each a list of codes).
            batch_size: Batch size used to read a sample dataset.
        """
        if isinstance(train, SampleDataset):
            sequences = [
                [*history, target] if target else history
                for _, history, target in self._iter_samples(train, batch_size)
            ]
        else:
            sequences = [[[str(c) for c in v] for v in seq] for seq in train]
        seen = {c for seq in sequences for visit in seq for c in visit}
        # Input codes are known from the feature vocabulary (fitted on the
        # inputs only, so no test label leaks in), so test histories with
        # codes unseen in training can still be ranked and predicted.
        inputs = set(self._feature_codes.values()) - _PAD_TOKENS
        self.codes = sorted(seen | inputs | set(self.label_codes))
        self.code_index = {c: i for i, c in enumerate(self.codes)}
        self.a_t = transition_matrix(sequences, self.codes)
        self.a_d = diagnosis_matrix(sequences, self.codes)
        logger.info(
            "II-KEA fitted on %d patients and %d codes.",
            len(sequences),
            len(self.codes),
        )

    def _check_fitted(self) -> None:
        if self.a_t is None or self.a_d is None:
            raise ValueError("Call fit(train_dataset) before predicting.")

    def _scores(self, history: Sequence[str]) -> np.ndarray:
        """Transition scores, with every known historical code set to 1.

        ``A_T[a, a] = 1`` already for codes with a next visit in training;
        this extends it to historical codes that never had one.
        """
        scores = transition_scores(history, self.a_t, self.code_index).copy()
        rows = [self.code_index[c] for c in history if c in self.code_index]
        scores[rows] = 1.0
        return scores

    def fallback_ranking(self, history: Sequence[str]) -> list[str]:
        """Ranks all codes with a positive transition score, best first.

        Historical codes come first (score 1, as ``A_T[a, a] = 1``), then the
        other codes by their highest transition probability from the history.
        A new code whose transition probability is also 1 still ranks after
        every historical code; ties keep the vocabulary order.

        Args:
            history: The patient's historical codes.

        Returns:
            The ranked codes.
        """
        self._check_fitted()
        scores = self._scores(history)
        seen = {self.code_index[c] for c in history if c in self.code_index}
        order = sorted(
            np.flatnonzero(scores > 0),
            key=lambda j: (j not in seen, -scores[j], j),
        )
        return [self.codes[j] for j in order]

    # -- forward (transition baseline) ---------------------------------------

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Scores every label code by its transition probability.

        This is the candidate-selection signal alone, without any LLM; the
        model has no trainable parameters.

        Args:
            **kwargs: A batch from :func:`~pyhealth.datasets.get_dataloader`.

        Returns:
            ``logit`` and ``y_prob`` of shape ``(batch, n_labels)`` and, with
            labels, ``y_true`` and the binary cross-entropy ``loss``.
        """
        self._check_fitted()
        histories = self._decode_visits(kwargs[self.feature_key])
        columns = [self.code_index[c] for c in self.label_codes]
        probs = np.stack(
            [
                self._scores([c for visit in h for c in visit])[columns]
                for h in histories
            ]
        )
        y_prob = torch.tensor(probs, dtype=torch.float32, device=self.device)
        y_prob = y_prob.clamp(1e-6, 1 - 1e-6)
        logit = torch.log(y_prob) - torch.log1p(-y_prob)
        results = {"logit": logit, "y_prob": y_prob}
        if self.label_key in kwargs:
            y_true = kwargs[self.label_key].to(self.device).float()
            results["y_true"] = y_true
            results["loss"] = torch.nn.functional.binary_cross_entropy(y_prob, y_true)
        return results

    # -- agents ---------------------------------------------------------------

    def _ask(self, llm: LLM, prompt: str, state: IIKEAPrediction) -> str | None:
        """Calls the LLM once; records the first error and returns None on failure."""
        state.n_llm_calls += 1
        try:
            return llm(SYSTEM_PROMPT, prompt)
        except Exception as error:  # noqa: BLE001 - any failure falls back
            message = f"{type(error).__name__}: {error}"
            state.error = state.error or message
            logger.warning("II-KEA LLM call failed: %s", message)
            return None

    def _knowledge(self, llm: LLM, state: IIKEAPrediction) -> list[str]:
        """Knowledge synthesis agent (Algorithm 1)."""
        if self.retriever is None:
            return []
        query = self._ask(
            llm,
            query_prompt(
                state.history,
                state.candidates,
                self.code_names,
                self.knowledge_description,
            ),
            state,
        )
        if not query:
            return []
        try:
            documents = list(self.retriever(_strip_reply(query), self.top_k_docs))
        except Exception as error:  # noqa: BLE001 - retrieval is optional
            state.error = state.error or f"{type(error).__name__}: {error}"
            logger.warning("II-KEA retrieval failed: %s", state.error)
            return []
        summaries = []
        for document in documents[: self.top_k_docs]:
            reply = self._ask(
                llm,
                summary_prompt(
                    document, state.history, state.candidates, self.code_names
                ),
                state,
            )
            if reply:
                summaries.append(_strip_reply(reply))
        return summaries

    def _causal_graph(self, llm: LLM, state: IIKEAPrediction) -> DAG:
        """Causal discovery agent (Algorithm 2)."""
        nodes = list(dict.fromkeys([*state.history, *state.candidates]))
        if not nodes:
            return {}
        reply = self._ask(
            llm, hypothesis_prompt(nodes, self.code_names, state.knowledge), state
        )
        dag = parse_dag(reply, nodes) if reply else None
        if dag is None:
            dag = {node: [] for node in nodes}
        memory = [(dag, dag_log_likelihood(dag, self.a_d, self.code_index))]
        for _ in range(self.max_iterations):
            reply = self._ask(
                llm, amendment_prompt(nodes, self.code_names, memory), state
            )
            amended = parse_dag(reply, nodes) if reply else None
            if amended is None or dags_equal(amended, memory[-1][0]):
                break
            memory.append(
                (amended, dag_log_likelihood(amended, self.a_d, self.code_index))
            )
        state.graph_scores = [score for _, score in memory]
        # The likelihood has no complexity penalty, so later (denser) graphs
        # do not always fit better: keep the best-scoring one, and the
        # earliest (simplest) of equally good graphs.
        best = max(range(len(memory)), key=lambda i: (memory[i][1], -i))
        return memory[best][0]

    def _decide(
        self, llm: LLM, state: IIKEAPrediction, clinician_comment: str | None
    ) -> None:
        """Decision-making agent (Algorithm 3)."""
        reply = self._ask(
            llm,
            decision_prompt(
                state.history,
                state.candidates,
                self.code_names,
                state.knowledge,
                state.causal_graph,
                clinician_comment,
            ),
            state,
        )
        if not reply:
            return
        predicted, explanation = parse_decision(reply, self.codes)
        if not predicted:
            # A reply that names no known code is malformed: keep the
            # transition baseline in predicted_codes and ranking.
            logger.warning("Decision reply named no known code; keeping baseline")
            return
        state.predicted_codes = predicted
        state.explanation = explanation
        state.ranking = merge_ranking(predicted, state.ranking)

    def predict_history(
        self,
        history: Sequence[Sequence[str]] | Sequence[str],
        llm: LLM | None = None,
        clinician_comment: str | None = None,
        patient_id: Any = None,
        targets: Sequence[str] | None = None,
    ) -> IIKEAPrediction:
        """Runs II-KEA for one patient given its diagnosis history.

        Use it to ask about a single patient, or to rerun a patient with a
        clinician comment (the paper's interaction).

        Args:
            history: The history visits (lists of codes) or a flat code list.
            llm: Any ``llm(system, prompt) -> str``. None returns the
                transition baseline without calling anything.
            clinician_comment: Optional free text for the decision agent.
            patient_id: Stored in the result.
            targets: The true codes, stored in the result.

        Returns:
            The :class:`IIKEAPrediction`.
        """
        self._check_fitted()
        flat = [
            normalize_code(c) if c not in self.code_index else c
            for item in history
            for c in ([item] if isinstance(item, str) else item)
        ]
        codes = list(dict.fromkeys(flat))
        scores = self._scores(codes)
        ranking = self.fallback_ranking(codes)
        state = IIKEAPrediction(
            patient_id=patient_id,
            history=codes,
            candidates=select_candidates(
                codes, scores, self.codes, self.threshold, self.max_candidates
            ),
            ranking=ranking,
            predicted_codes=[
                c
                for c in ranking
                if scores[self.code_index[c]] >= self.baseline_threshold
            ],
            targets=list(targets or []),
        )
        if llm is None:
            return state
        state.knowledge = self._knowledge(llm, state)
        state.causal_graph = self._causal_graph(llm, state)
        self._decide(llm, state, clinician_comment)
        return state

    def predict(
        self,
        dataset: SampleDataset,
        llm: LLM | None = None,
        clinician_comment: str | None = None,
        batch_size: int = 64,
    ) -> list[IIKEAPrediction]:
        """Predicts the next-visit codes of every sample.

        Args:
            dataset: The samples to predict (for example the test split).
            llm: Any ``llm(system, prompt) -> str``. None returns the
                transition baseline.
            clinician_comment: Optional comment passed to every decision.
            batch_size: Batch size used to read the dataset.

        Returns:
            One :class:`IIKEAPrediction` per sample, in dataset order.
        """
        self._check_fitted()
        return [
            self.predict_history(
                history, llm, clinician_comment, patient_id=pid, targets=targets
            )
            for pid, history, targets in self._iter_samples(dataset, batch_size)
        ]

    # -- evaluation -------------------------------------------------------------

    def evaluate(
        self, predictions: Sequence[IIKEAPrediction], ks: Iterable[int] = (10, 20)
    ) -> dict[str, float]:
        """Computes weighted F1 and recall@k, as in the paper.

        ``w-F1`` compares ``predicted_codes`` with the targets over the code
        vocabulary, weighting each code by its support. ``R@k`` is the mean,
        over samples with targets, of the share of true codes in the top
        ``k`` of ``ranking``.

        Args:
            predictions: The output of :meth:`predict`.
            ks: The cut-offs. The paper uses 10 and 20.

        Returns:
            ``{"w-F1": ..., "R@k": ...}``, as fractions in ``[0, 1]``.
        """
        return {
            "w-F1": weighted_f1(
                [p.targets for p in predictions],
                [p.predicted_codes for p in predictions],
                self.codes or self.label_codes,
            ),
            **{
                f"R@{k}": recall_at_k(
                    [p.targets for p in predictions],
                    [p.ranking for p in predictions],
                    k,
                )
                for k in ks
            },
        }


def recall_at_k(
    targets: Sequence[Sequence[str]], rankings: Sequence[Sequence[str]], k: int
) -> float:
    """Mean share of true codes found in the top ``k`` of each ranking.

    Samples without targets are skipped. This is the paper's R@k and equals
    ``recall@k`` of :func:`~pyhealth.metrics.multilabel_metrics_fn` on
    in-vocabulary codes; it works on code lists, so rankings that hold only
    some codes (with no scores for the rest) need no probability matrix, and
    true codes outside the vocabulary still count as misses.

    Examples:
        >>> recall_at_k([["A", "B"], []], [["A", "C"], ["A"]], 1)
        0.5
    """
    scores = [
        len(set(rank[:k]) & set(true)) / len(set(true))
        for true, rank in zip(targets, rankings)
        if true
    ]
    return float(np.mean(scores)) if scores else 0.0


def weighted_f1(
    targets: Sequence[Sequence[str]],
    predicted: Sequence[Sequence[str]],
    codes: Sequence[str],
) -> float:
    """Support-weighted F1 over a code vocabulary (multi-label).

    Codes outside ``codes`` are ignored. This equals ``f1_weighted`` of
    :func:`~pyhealth.metrics.multilabel_metrics_fn` on the multi-hot code
    sets; it takes code lists directly because the decision agent returns a
    set of codes, not a probability per label to threshold.

    Examples:
        >>> weighted_f1([["A"], ["B"]], [["A"], ["A"]], ["A", "B"])
        0.3333333333333333
    """
    index = {c: i for i, c in enumerate(codes)}

    def multi_hot(rows: Sequence[Sequence[str]]) -> np.ndarray:
        matrix = np.zeros((len(rows), len(codes)), dtype=bool)
        for r, row in enumerate(rows):
            for code in row:
                if code in index:
                    matrix[r, index[code]] = True
        return matrix

    y_true, y_pred = multi_hot(targets), multi_hot(predicted)
    support = y_true.sum(axis=0)
    if support.sum() == 0:
        return 0.0
    tp = (y_true & y_pred).sum(axis=0)
    denom = y_true.sum(axis=0) + y_pred.sum(axis=0)
    f1 = np.divide(2 * tp, denom, out=np.zeros(len(codes)), where=denom > 0)
    return float((f1 * support).sum() / support.sum())
