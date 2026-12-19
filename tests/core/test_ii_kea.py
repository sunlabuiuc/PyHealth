"""Tests for II-KEA (knowledge-enhanced agentic causal discovery).

Contributor: Patthamon Charaschimpleekul (GitHub: PatthamonCharaschimpleekul)
Paper: Han et al., "No Black Boxes: Interpretable and Interactable Predictive
    Healthcare with Knowledge-Enhanced Agentic Causal Discovery", EMNLP 2025,
    https://arxiv.org/abs/2505.16288

All tests use a handful of synthetic patients and plain Python functions as
LLMs and retrievers: no MIMIC data, downloads or network calls.
"""

import math
import unittest
from datetime import UTC, datetime
from typing import ClassVar

import numpy as np
import polars as pl
import torch

from pyhealth.data import Patient
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.metrics import multilabel_metrics_fn
from pyhealth.models import IIKEA, IIKEAPrediction, KeywordRetriever
from pyhealth.models.ii_kea import (
    SEP_TOKEN,
    SYSTEM_PROMPT,
    amendment_prompt,
    dag_log_likelihood,
    dags_equal,
    decision_prompt,
    diagnosis_matrix,
    hypothesis_prompt,
    make_acyclic,
    merge_ranking,
    normalize_code,
    parse_dag,
    parse_decision,
    query_prompt,
    recall_at_k,
    select_candidates,
    summary_prompt,
    transition_matrix,
    transition_scores,
    weighted_f1,
)
from pyhealth.tasks import NextVisitDiagnosisPredictionMIMIC3

# Hypertension (4019), heart failure (4280), diabetes (25000), acute kidney
# failure (5849), chronic kidney disease (5853).
SAMPLES = [
    {
        "patient_id": "p1",
        "conditions": [["4019"]],
        "next_conditions": ["4019", "4280"],
    },
    {
        "patient_id": "p2",
        "conditions": [["4019"], ["25000"]],
        "next_conditions": ["25000", "5849"],
    },
    {
        "patient_id": "p3",
        "conditions": [["25000"]],
        "next_conditions": ["5853", "25000"],
    },
    {
        "patient_id": "p4",
        "conditions": [["4019", "25000"]],
        "next_conditions": ["4280", "5853"],
    },
]


def make_dataset(samples=SAMPLES):
    return create_sample_dataset(
        samples=samples,
        input_schema={"conditions": "nested_sequence"},
        output_schema={"next_conditions": "multilabel"},
        dataset_name="ii_kea_test",
    )


class ScriptedLLM:
    """A fake LLM that answers by prompt type and records every call."""

    def __init__(self, dag='{"4280": ["4019"]}', amendments=None, decision=None):
        self.dag = dag
        self.amendments = list(amendments or [])
        self.decision = decision or f'["428.0", "585.3"] {SEP_TOKEN} HTN -> HF.'
        self.calls = []

    def __call__(self, system, prompt):
        self.calls.append((system, prompt))
        if prompt.startswith("Write one search query"):
            return "hypertension heart failure"
        if prompt.startswith("Summarize the document"):
            return "Hypertension raises the risk of heart failure."
        if prompt.startswith("Propose a directed acyclic graph"):
            return self.dag
        if prompt.startswith("Below are the causal graphs"):
            return self.amendments.pop(0) if self.amendments else self.dag
        return self.decision

    def kinds(self):
        return [prompt.split()[0] for _, prompt in self.calls]


class TestMatrices(unittest.TestCase):
    sequences: ClassVar[list] = [
        [["A"], ["B"]],
        [["A"], ["A", "C"]],
        [["B"], ["C"], ["C"]],
    ]
    codes: ClassVar[list] = ["A", "B", "C"]

    def test_transition_matrix(self):
        a_t = transition_matrix(self.sequences, self.codes)
        np.testing.assert_allclose(a_t[0], [1.0, 0.5, 0.5])
        np.testing.assert_allclose(a_t[1], [0.0, 1.0, 1.0])
        np.testing.assert_allclose(a_t[2], [0.0, 0.0, 1.0])

    def test_transition_ignores_unknown_codes_and_single_visits(self):
        a_t = transition_matrix([[["A", "Z"], ["Z"]], [["B"]]], self.codes)
        np.testing.assert_allclose(a_t[0], [1.0, 0.0, 0.0])
        np.testing.assert_allclose(a_t[1], [0.0, 0.0, 0.0])

    def test_diagnosis_matrix_uses_revisits(self):
        a_d = diagnosis_matrix(self.sequences, self.codes)
        self.assertEqual(a_d.tolist(), [[0, 1, 0], [1, 0, 1], [0, 0, 1]])
        self.assertEqual(diagnosis_matrix([], self.codes).shape, (0, 3))

    def test_transition_scores_and_candidates(self):
        a_t = transition_matrix(self.sequences, self.codes)
        index = {c: i for i, c in enumerate(self.codes)}
        scores = transition_scores(["A", "unknown"], a_t, index)
        np.testing.assert_allclose(scores, [1.0, 0.5, 0.5])
        self.assertEqual(select_candidates(["A"], scores, self.codes), ["B", "C"])
        self.assertEqual(
            select_candidates(["A"], scores, self.codes, max_candidates=1), ["B"]
        )
        self.assertEqual(
            select_candidates(["A"], scores, self.codes, threshold=0.6), []
        )
        np.testing.assert_allclose(transition_scores([], a_t, index), [0, 0, 0])

    def test_log_likelihood_matches_brute_force(self):
        rng = np.random.default_rng(0)
        a_d = rng.integers(0, 2, size=(30, 3)).astype(np.int8)
        index = {"A": 0, "B": 1, "C": 2}
        dag = {"A": [], "B": ["A"], "C": ["A", "B"]}

        def clip(p):
            return min(max(p, 1e-9), 1 - 1e-9)

        expected = 0.0
        for node, parents in dag.items():
            x = a_d[:, index[node]]
            cols = [index[p] for p in parents]
            for i in range(len(x)):
                mask = np.all(a_d[:, cols] == a_d[i, cols], axis=1)
                p = clip(x[mask].mean())
                expected += x[i] * math.log(p) + (1 - x[i]) * math.log(1 - p)
        self.assertAlmostEqual(dag_log_likelihood(dag, a_d, index), expected)

    def test_log_likelihood_edge_cases(self):
        index = {"A": 0, "B": 1}
        a_d = np.array([[1, 1], [0, 0]], dtype=np.int8)
        self.assertEqual(dag_log_likelihood({"A": []}, a_d[:0], index), 0.0)
        # Unknown nodes and self-parents are ignored.
        self.assertAlmostEqual(
            dag_log_likelihood({"Z": ["A"], "A": ["A"]}, a_d, index),
            dag_log_likelihood({"A": []}, a_d, index),
        )
        # A perfect parent explains its child better than no parent.
        self.assertGreater(
            dag_log_likelihood({"B": ["A"]}, a_d, index),
            dag_log_likelihood({"B": []}, a_d, index),
        )


class TestParsing(unittest.TestCase):
    def test_normalize_code(self):
        self.assertEqual(normalize_code("428.0"), "4280")
        self.assertEqual(normalize_code(" e880.9 "), "E8809")

    def test_make_acyclic(self):
        dag = make_acyclic({"A": ["B"], "B": ["C"], "C": ["A", "C"]})
        self.assertEqual(dag, {"A": ["B"], "B": ["C"], "C": []})

    def test_parse_dag(self):
        nodes = ["4019", "4280", "5849"]
        reply = (
            "<think>a long thought</think>Here it is:\n```json\n"
            '{"428.0 (heart failure)": ["401.9", "999"], "5849": "4280",'
            ' "Z": ["4019"]}\n```'
        )
        self.assertEqual(
            parse_dag(reply, nodes),
            {"4019": [], "4280": ["4019"], "5849": ["4280"]},
        )
        self.assertIsNone(parse_dag("no graph here", nodes))
        self.assertIsNone(parse_dag("[1, 2]", nodes))

    def test_parse_dag_breaks_cycles(self):
        dag = parse_dag('{"4019": ["4280"], "4280": ["4019"]}', ["4019", "4280"])
        self.assertEqual(dag, {"4019": ["4280"], "4280": []})

    def test_dags_equal(self):
        self.assertTrue(dags_equal({"A": ["B", "C"]}, {"A": ["C", "B"]}))
        self.assertFalse(dags_equal({"A": []}, {"A": [], "B": []}))
        self.assertFalse(dags_equal({"A": ["B"]}, {"A": []}))

    def test_parse_decision(self):
        codes = ["4019", "4280", "5849"]
        self.assertEqual(
            parse_decision(f'["428.0", "428.0", "1"] {SEP_TOKEN} why', codes),
            (["4280"], "why"),
        )
        # Without a JSON list, codes are read from the text before <SEP>.
        self.assertEqual(
            parse_decision(f"Likely 584.9 and 401.9 {SEP_TOKEN} 428.0", codes),
            (["5849", "4019"], "428.0"),
        )
        self.assertEqual(parse_decision("", codes), ([], ""))

    def test_merge_ranking(self):
        self.assertEqual(merge_ranking(["C", "C"], ["A", "C", "B"]), ["C", "A", "B"])

    def test_metrics_match_pyhealth_multilabel_metrics(self):
        codes = ["A", "B", "C", "D"]
        targets = [["A", "C"], ["B"], ["C", "D"]]
        predicted = [["A"], ["B", "D"], ["C", "D", "A"]]
        rankings = [["A", "B", "C"], ["D", "B", "A"], ["C", "A", "D"]]

        def multi_hot(rows, scores=False):
            out = np.zeros((len(rows), len(codes)))
            for r, row in enumerate(rows):
                for rank, code in enumerate(row):
                    out[r, codes.index(code)] = 1.0 / (rank + 1) if scores else 1
            return out

        y_true = multi_hot(targets)
        reference = multilabel_metrics_fn(
            y_true, multi_hot(predicted), metrics=["f1_weighted"]
        )
        self.assertAlmostEqual(
            weighted_f1(targets, predicted, codes), reference["f1_weighted"]
        )
        reference = multilabel_metrics_fn(
            y_true, multi_hot(rankings, scores=True), metrics=["recall@2"]
        )
        self.assertAlmostEqual(recall_at_k(targets, rankings, 2), reference["recall@2"])

    def test_metrics(self):
        self.assertAlmostEqual(recall_at_k([["A", "B"]], [["B", "C", "A"]], 2), 0.5)
        self.assertEqual(recall_at_k([[]], [["A"]], 1), 0.0)
        self.assertAlmostEqual(
            weighted_f1([["A"], ["B"]], [["A"], ["A"]], ["A", "B"]), 1 / 3
        )
        self.assertEqual(weighted_f1([[]], [["A"]], ["A"]), 0.0)


class TestPrompts(unittest.TestCase):
    names: ClassVar[dict] = {"4019": "Hypertension", "4280": "Heart failure"}

    def test_prompts_mention_inputs(self):
        self.assertIn(
            "4019 (Hypertension)",
            query_prompt(["4019"], ["4280"], self.names, "A wiki."),
        )
        self.assertIn("Doc text", summary_prompt("Doc text", ["4019"], [], {}))
        hypothesis = hypothesis_prompt(["4019", "4280"], self.names, ["Background."])
        self.assertIn("Background.", hypothesis)
        self.assertIn('{"4019": ["4280"]}', hypothesis)
        amendment = amendment_prompt(["4019"], {}, [({"4019": []}, -1.23456)])
        self.assertIn("-1.2346", amendment)
        decision = decision_prompt(
            ["4019"], ["4280"], self.names, [], {"4280": ["4019"]}, "Watch the heart."
        )
        self.assertIn("Watch the heart.", decision)
        self.assertIn(SEP_TOKEN, decision)
        self.assertIn("(no retrieved knowledge)", decision)

    def test_keyword_retriever(self):
        retriever = KeywordRetriever(
            ["Diabetes harms the kidney.", "Hypertension and heart failure.", "Cats."]
        )
        self.assertEqual(
            retriever("heart failure risk", 2), ["Hypertension and heart failure."]
        )
        self.assertEqual(retriever("unrelated words", 3), [])


class TestIIKEA(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.dataset = make_dataset()
        self.model = IIKEA(self.dataset)
        self.model.fit(self.dataset)

    def test_init_validation(self):
        with self.assertRaises(ValueError):
            IIKEA(self.dataset, threshold=1.5)
        with self.assertRaises(ValueError):
            IIKEA(self.dataset, max_candidates=0)
        with self.assertRaises(ValueError):
            IIKEA(self.dataset, feature_key="missing")
        binary = create_sample_dataset(
            samples=[
                {"patient_id": "a", "conditions": [["x"]], "label": 0},
                {"patient_id": "b", "conditions": [["y"]], "label": 1},
            ],
            input_schema={"conditions": "nested_sequence"},
            output_schema={"label": "binary"},
        )
        with self.assertRaises(ValueError):
            IIKEA(binary)

    def test_requires_fit(self):
        model = IIKEA(self.dataset)
        with self.assertRaises(ValueError):
            model.predict(self.dataset)

    def test_fit_counts_training_sequences(self):
        model = self.model
        self.assertEqual(model.codes, ["25000", "4019", "4280", "5849", "5853"])
        row = model.a_t[model.code_index["4019"]]
        # 4019 has a next visit in p1, p2 and p4; 4280 is in the next visit
        # of p1 and p4.
        self.assertAlmostEqual(row[model.code_index["4280"]], 2 / 3)
        self.assertEqual(model.a_d.shape, (4, 5))

    def test_fit_from_sequences(self):
        model = IIKEA(self.dataset)
        model.fit([[["4019"], ["4280"]]])
        self.assertEqual(model.a_d.shape, (1, 5))
        self.assertEqual(model.fallback_ranking(["4019"]), ["4019", "4280"])
        # 25000 never appears in these training sequences but is a known
        # input code, so a history with it still ranks it first.
        self.assertEqual(
            model.fallback_ranking(["25000", "4019"]), ["25000", "4019", "4280"]
        )

    def test_history_ranks_before_certain_transitions(self):
        model = IIKEA(self.dataset)
        # 5853 is always followed by 25000, so A_T[5853, 25000] = 1, and
        # 25000 comes first in the vocabulary; the history still ranks first.
        model.fit([[["5853"], ["25000"]]])
        self.assertEqual(model.a_t[model.code_index["5853"]].max(), 1.0)
        self.assertEqual(model.fallback_ranking(["5853"]), ["5853", "25000"])

    def test_forward_scores_labels(self):
        batch = next(iter(get_dataloader(self.dataset, batch_size=4, shuffle=False)))
        out = self.model(**batch)
        n_labels = len(self.model.label_codes)
        self.assertEqual(out["y_prob"].shape, (4, n_labels))
        self.assertEqual(out["logit"].shape, (4, n_labels))
        self.assertTrue(torch.all((out["y_prob"] > 0) & (out["y_prob"] < 1)))
        self.assertTrue(torch.isfinite(out["loss"]))
        # Patient p1's historical code gets the top score.
        first = dict(zip(self.model.label_codes, out["y_prob"][0].tolist()))
        self.assertEqual(max(first, key=first.get), "4019")

    def test_predict_without_llm_is_the_transition_baseline(self):
        predictions = self.model.predict(self.dataset)
        self.assertEqual(len(predictions), 4)
        first = predictions[0]
        self.assertIsInstance(first, IIKEAPrediction)
        self.assertEqual(first.patient_id, "p1")
        self.assertEqual(first.history, ["4019"])
        self.assertEqual(first.ranking[0], "4019")
        self.assertNotIn("4019", first.candidates)
        self.assertEqual(sorted(first.targets), ["4019", "4280"])
        self.assertEqual(first.n_llm_calls, 0)
        self.assertIn("4280", first.predicted_codes)

    def test_full_pipeline_with_knowledge(self):
        retriever = KeywordRetriever(
            ["Hypertension leads to heart failure.", "Diabetes damages kidneys."]
        )
        model = IIKEA(self.dataset, retriever=retriever, top_k_docs=2)
        model.fit(self.dataset)
        llm = ScriptedLLM()
        result = model.predict_history([["401.9"]], llm=llm)
        self.assertEqual(result.history, ["4019"])
        self.assertEqual(
            result.knowledge, ["Hypertension raises the risk of heart failure."]
        )
        self.assertEqual(result.causal_graph["4280"], ["4019"])
        self.assertEqual(result.predicted_codes, ["4280", "5853"])
        self.assertEqual(result.ranking[:2], ["4280", "5853"])
        self.assertEqual(result.explanation, "HTN -> HF.")
        self.assertEqual(len(result.graph_scores), 1)
        self.assertIsNone(result.error)
        # query, 1 summary (1 matching doc), hypothesis, 1 amendment, decision
        self.assertEqual(
            llm.kinds(), ["Write", "Summarize", "Propose", "Below", "Predict"]
        )
        self.assertEqual(result.n_llm_calls, 5)
        self.assertTrue(all(system == SYSTEM_PROMPT for system, _ in llm.calls))

    def test_amendment_loop(self):
        model = IIKEA(self.dataset, max_iterations=2)
        model.fit(self.dataset)
        llm = ScriptedLLM(
            dag="{}",
            amendments=['{"4280": ["4019"]}', '{"4280": ["4019"], "25000": ["4019"]}'],
        )
        result = model.predict_history(["4019"], llm=llm)
        self.assertEqual(llm.kinds().count("Below"), 2)
        self.assertEqual(len(result.graph_scores), 3)
        self.assertEqual(result.causal_graph["25000"], ["4019"])
        # The graph scores are recorded in the next amendment prompt.
        self.assertIn("log_likelihood", llm.calls[2][1])

    def test_returns_best_scoring_graph(self):
        # The amendment drops the helpful edge 4019 -> 4280, which fits worse,
        # so the first graph is kept.
        llm = ScriptedLLM(dag='{"4280": ["4019"]}', amendments=["{}", "{}"])
        result = self.model.predict_history(["4019"], llm=llm)
        self.assertEqual(len(result.graph_scores), 2)
        self.assertGreater(result.graph_scores[0], result.graph_scores[1])
        self.assertEqual(result.causal_graph["4280"], ["4019"])

    def test_clinician_comment_reaches_decision(self):
        llm = ScriptedLLM()
        self.model.predict_history(["4019"], llm=llm, clinician_comment="Renal focus.")
        self.assertIn("Renal focus.", llm.calls[-1][1])

    def test_failing_llm_falls_back(self):
        def broken(system, prompt):
            raise RuntimeError("down")

        result = self.model.predict_history(["4019"], llm=broken)
        self.assertEqual(result.error, "RuntimeError: down")
        self.assertEqual(result.ranking, self.model.fallback_ranking(["4019"]))
        self.assertTrue(all(not parents for parents in result.causal_graph.values()))

    def test_malformed_replies_fall_back(self):
        llm = ScriptedLLM(dag="not json", decision="I cannot tell.")
        result = self.model.predict_history(["4019"], llm=llm)
        self.assertTrue(all(not parents for parents in result.causal_graph.values()))
        baseline = self.model.predict_history(["4019"], llm=None)
        self.assertEqual(result.predicted_codes, baseline.predicted_codes)
        self.assertTrue(result.predicted_codes)
        self.assertEqual(result.ranking, self.model.fallback_ranking(["4019"]))

    def test_predict_and_evaluate(self):
        llm = ScriptedLLM(decision=f'["4280", "25000", "5853"] {SEP_TOKEN} ok')
        predictions = self.model.predict(self.dataset, llm=llm)
        scores = self.model.evaluate(predictions, ks=(1, 3))
        self.assertEqual(set(scores), {"w-F1", "R@1", "R@3"})
        for value in scores.values():
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)
        expected = recall_at_k(
            [p.targets for p in predictions], [p.ranking for p in predictions], 3
        )
        self.assertAlmostEqual(scores["R@3"], expected)

    def test_unknown_history_codes(self):
        result = self.model.predict_history(["V9999"], llm=None)
        self.assertEqual(result.candidates, [])
        self.assertEqual(result.ranking, [])


def make_patient(patient_id, visits):
    """A synthetic MIMIC-III patient with admissions and diagnoses_icd events."""
    rows = []
    for hadm_id, admittime, codes in visits:
        rows.append(
            {
                "event_type": "admissions",
                "timestamp": admittime,
                "admissions/hadm_id": hadm_id,
            }
        )
        for code in codes:
            rows.append(
                {
                    "event_type": "diagnoses_icd",
                    "timestamp": admittime,
                    "diagnoses_icd/hadm_id": hadm_id,
                    "diagnoses_icd/icd9_code": code,
                }
            )
    return Patient(patient_id=patient_id, data_source=pl.DataFrame(rows))


class TestIIKEAWithNextVisitTask(unittest.TestCase):
    """Runs II-KEA on samples made by the real MIMIC-III next-visit task."""

    def test_task_samples_end_to_end(self):
        t1, t2, t3 = (datetime(2100, m, 1, tzinfo=UTC) for m in (1, 2, 3))
        patients = [
            make_patient("p1", [("h1", t1, ["4019"]), ("h2", t2, ["4019", "4280"])]),
            make_patient(
                "p2",
                [
                    ("h3", t1, ["4019"]),
                    ("h4", t2, ["25000"]),
                    ("h5", t3, ["25000", "5849"]),
                ],
            ),
            make_patient("p3", [("h6", t1, ["25000"]), ("h7", t2, ["5853"])]),
        ]
        task = NextVisitDiagnosisPredictionMIMIC3()
        samples = [s for patient in patients for s in task(patient)]
        self.assertEqual(len(samples), 3)
        dataset = create_sample_dataset(
            samples=samples,
            input_schema=task.input_schema,
            output_schema=task.output_schema,
            dataset_name="ii_kea_task_test",
        )
        model = IIKEA(dataset)
        model.fit(dataset)
        llm = ScriptedLLM(decision=f'["428.0", "584.9"] {SEP_TOKEN} ok')
        predictions = model.predict(dataset, llm=llm)
        by_patient = {p.patient_id: p for p in predictions}
        self.assertEqual(by_patient["p2"].history, ["4019", "25000"])
        self.assertEqual(sorted(by_patient["p2"].targets), ["25000", "5849"])
        self.assertEqual(by_patient["p1"].predicted_codes, ["4280", "5849"])
        scores = model.evaluate(predictions, ks=(2,))
        self.assertGreater(scores["R@2"], 0.0)


if __name__ == "__main__":
    unittest.main()
