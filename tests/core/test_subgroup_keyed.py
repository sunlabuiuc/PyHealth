# Zhaojie Chai (ZhaojieC)
"""Exercise one native task, two same-label batches and no repeat inference."""

from copy import deepcopy
from unittest import TestCase

from examples.subgroup_keyed import Toy, evaluate, extend
from pyhealth.benchmarks.subgroup_keyed import keyed_run


class Echo(Toy):
    def forward(self, **batch):
        out = super().forward(**batch)
        out["token"] = batch["token"]
        return out


class TestKeyed(TestCase):
    def test_native(self):
        model = Toy()
        base, run = evaluate(model)
        original = deepcopy(base)
        result = extend(base, run)
        missing = extend(base, run, minimum=3)
        self.assertEqual(model.calls, 2)
        self.assertEqual(base, original)
        self.assertEqual(base.metrics["roc_auc"]["mean"], 0.75)
        self.assertEqual(len(run[2]), 8)
        for i, scores in enumerate([(0.9, 0.7), (0.8, 0.6), (0.4, 0.1), (0.5, 0.2)]):
            for visit, score in zip(("10", "20"), scores):
                self.assertEqual(
                    [
                        r["prob"]
                        for r in run[2]
                        if r["patient_id"] == f"toy-{i}" and r["stay_id"] == visit
                    ],
                    [score],
                )
        for out in (result, missing):
            for name, value in original.metrics.items():
                self.assertEqual(out.metrics[name], value)
                self.assertEqual(
                    out.metadata["seeds"]["7"]["metrics"][name],
                    original.metadata["seeds"]["7"]["metrics"][name],
                )
        for name, value in [("worst_auc__sex", 1.0), ("sex_auroc_gap", 0.0)]:
            self.assertEqual(result.metrics[name]["mean"], value)
            self.assertIsNone(missing.metadata["seeds"]["7"]["metrics"][name])
            self.assertNotIn(name, missing.metrics)

    def test_same_label_echo(self):
        model = Echo()
        with self.assertRaisesRegex(ValueError, "Output order"):
            evaluate(model)
        self.assertEqual(model.calls, 2)

    def test_validation_before_filtering(self):
        a = {"patient_id": "p", "stay_id": "s", "as_of": "a", "label": 1}
        b = dict(a, as_of="b", included=False)

        def collect(keys, labels=(1, 1), probs=(0.1, 0.2)):
            return keyed_run(
                [a, b],
                keys,
                labels,
                probs,
                expected_keys=list(keys),
                seed=7,
                threshold=0.5,
            )

        self.assertEqual(collect([a, b])[1], [a])
        for keys in ([a, a], [a, dict(b, as_of="c")], [a, dict(b, as_of=" ")]):
            with self.assertRaises(ValueError):
                collect(keys)
        with self.assertRaises(ValueError):
            collect([a], [1], [0.1])
        with self.assertRaises(ValueError):
            collect([a, b], [1, 0])
        with self.assertRaises(ValueError):
            collect([a, b], probs=[0.1])
        with self.assertRaises(ValueError):
            collect([a, b], probs=[0.1, float("nan")])
