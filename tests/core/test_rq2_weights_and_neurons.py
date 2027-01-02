# Author: Zhaojie Chai
# Description: Regression tests for the RQ2 weights-and-neurons example.

"""Synthetic regression tests for the RQ2 weights-and-neurons example."""

import itertools
import json
import statistics
import unittest
from unittest.mock import Mock, patch

from examples.interpretability import weights_and_neurons as demo


def _constant(system, user):
    """Keep the decoded rule while replacing the descriptions with public means."""
    answer = json.loads(demo.decode_weights(system, user))
    answer["descriptions"] = [{"constant": x} for x in json.loads(user)["mean"]]
    return json.dumps(answer)


def _drop_signal(system, user):
    """Keep the exact descriptions but always select just one active feature."""
    answer = json.loads(demo.decode_weights(system, user))
    first = answer["rule"]["features"][0]
    answer["rule"] = {"kind": "single", "features": [first]}
    return json.dumps(answer)


class WeightsAndNeuronsTest(unittest.TestCase):
    def test_order_is_not_identifiable_from_supported_layouts(self):
        """Both order explanations match, even though they disagree off support."""
        control = demo.temporal_diagnostic()
        self.assertEqual(
            control["supported"],
            {
                "n": 224,
                "errors": {"before": 0, "first_then": 0, "both": 70},
            },
        )
        self.assertEqual(
            control["shifted_unlabeled"],
            {
                "n": 329,
                "positive_predictions": {"before": 329, "first_then": 0, "both": 329},
            },
        )

    def test_all_singletons_and_pairs_under_permutation(self):
        for seed, count in itertools.product((0, 17, 42), (1, 2)):
            for features in itertools.combinations(range(4), count):
                with self.subTest(seed=seed, features=features):
                    scores = demo.evaluate(
                        demo.decode_weights,
                        wired=features,
                        planted=features[::-1],
                        seed=seed,
                    )
                    self.assertEqual(scores["n"], 16)
                    self.assertEqual(scores["simulation_mae"], [0.0] * 4)
                    self.assertTrue(scores["rule_recovered"])
                    self.assertEqual(scores["rule_accuracy"], 1)
                    self.assertEqual(scores["model_accuracy"], 1)
                    self.assertEqual(scores["rule_model_agreement"], 1)

    def test_rule_error_and_model_error_are_different(self):
        wrong = demo.evaluate(_drop_signal, wired=(1, 3), planted=(1, 3))
        weak = demo.evaluate(demo.decode_weights, wired=(1,), planted=(1, 3))
        for case in (wrong, weak):
            self.assertEqual(case["simulation_mae"], [0.0] * 4)
            self.assertFalse(case["rule_recovered"])
            self.assertEqual(case["rule_accuracy"], 12 / 16)
        self.assertEqual(wrong["model_accuracy"], 1)
        self.assertEqual(wrong["rule_model_agreement"], 12 / 16)
        self.assertEqual(weak["model_accuracy"], 12 / 16)
        self.assertEqual(weak["rule_model_agreement"], 1)

    def test_changing_only_bias_can_break_behavior_despite_exact_rule(self):
        model, order = demo._build((0, 2), 42)
        # A lower threshold turns a conjunction into an inclusive OR.
        altered = model._replace(output=model.output[:-1] + (-0.5,))
        with patch.object(demo, "_build", return_value=(altered, order)):
            scores = demo.evaluate(demo.decode_weights, wired=(0, 2), planted=(0, 2))
        self.assertEqual(scores["simulation_mae"], [0.0] * 4)
        self.assertTrue(scores["rule_recovered"])
        self.assertEqual(scores["rule_accuracy"], 1)
        self.assertEqual(scores["model_accuracy"], 8 / 16)
        self.assertEqual(scores["rule_model_agreement"], 8 / 16)

    def test_actual_messages_ignore_private_changes(self):
        spy = Mock(wraps=demo.decode_weights)
        clean = demo.evaluate(spy, wired=(2,), planted=(2,), holdout_seed=2)
        mixed = demo.evaluate(spy, wired=(2,), planted=(0, 2), holdout_seed=33)
        self.assertNotEqual(clean["model_accuracy"], mixed["model_accuracy"])
        self.assertEqual(spy.call_count, 2)
        first, second = spy.call_args_list
        self.assertEqual(first, second)
        self.assertFalse(first.kwargs)
        system, user = first.args
        self.assertIs(type(system), str)
        self.assertIs(type(user), str)
        self.assertEqual(system, demo._SYSTEM)
        self.assertEqual(set(json.loads(user)), {"weights", "mean", "std"})
        self.assertEqual(set(json.loads(user)["weights"]), {"hidden", "output"})

    def test_same_changed_model_drives_prompts_and_held_out_activations(self):
        model, order = demo._build((1, 3), 17)
        rows = demo._calibration(17)
        held = [tuple(r[i] for i in order) for r in demo._holdout(7)]
        self.assertTrue(set(rows).isdisjoint(held))
        # Scale one unit and compensate in the readout. Labels must stay fixed.
        active = next(k for k, w in enumerate(model.output[:-1]) if w > 0)
        hidden, output = list(model.hidden), list(model.output)
        hidden[active] = tuple(2 * w for w in hidden[active])
        output[active] /= 2
        changed = demo._Model(tuple(hidden), tuple(output))

        def values(inputs, weights):
            j = weights.index(max(weights))
            return [weights[j] * max(0, x[j]) for x in inputs]

        expected = {
            "weights": {"hidden": hidden, "output": output},
            "mean": [statistics.fmean(values(rows, w)) for w in hidden],
            "std": [statistics.pstdev(values(rows, w)) for w in hidden],
        }
        spy = Mock(wraps=_constant)
        with patch.object(demo, "_build", return_value=(changed, order)):
            report = demo.evaluate(spy, wired=(1, 3), planted=(1, 3), seed=17)
        system, user = spy.call_args.args
        self.assertEqual(system, demo._SYSTEM)
        self.assertEqual(
            user, json.dumps(expected, sort_keys=True, separators=(",", ":"))
        )
        self.assertTrue(report["rule_recovered"])
        self.assertEqual(report["model_accuracy"], 1)
        for k, weights in enumerate(hidden):
            err = [abs(v - expected["mean"][k]) for v in values(held, weights)]
            self.assertGreater(report["simulation_mae"][k], 0)
            self.assertAlmostEqual(report["simulation_mae"][k], statistics.fmean(err))

    def test_no_holdout_before_valid_immutable_proposal(self):
        events = []
        freeze = demo._freeze
        holdout = demo._holdout

        def checked(reply):
            value = freeze(reply)
            with self.assertRaises(TypeError):
                value.descriptions[0][0] = 2
            with self.assertRaises(TypeError):
                value.features[0] = 3
            events.append("sealed")
            return value

        def load(seed):
            self.assertEqual(events, ["sealed"])
            events.append("loaded")
            return holdout(seed)

        with (
            patch.object(demo, "_freeze", checked),
            patch.object(demo, "_holdout", load),
        ):
            demo.evaluate(demo.decode_weights, wired=(0,), planted=(0,))
        self.assertEqual(events, ["sealed", "loaded"])

    def test_reject_overlap_in_the_same_coordinates(self):
        _, order = demo._build((1,), 42)
        repeated = tuple(demo._holdout(7)[0][i] for i in order)
        backend = Mock(side_effect=AssertionError)
        with (
            patch.object(demo, "_calibration", return_value=(repeated,) * 32),
            self.assertRaisesRegex(ValueError, "Overlapping"),
        ):
            demo.evaluate(backend, wired=(1,), planted=(1,))
        backend.assert_not_called()

    def test_missing_sign_pattern_is_rejected(self):
        with (
            patch.object(demo, "_holdout", return_value=(demo._holdout(7)[0],) * 16),
            self.assertRaisesRegex(ValueError, "Incomplete"),
        ):
            demo.evaluate(demo.decode_weights, wired=(1,), planted=(1,))

    def test_invalid_holdout_is_not_scored(self):
        with (
            patch.object(demo, "_holdout", return_value=((1.1,) * 4,) * 16),
            self.assertRaisesRegex(ValueError, "Invalid evaluation panel"),
        ):
            demo.evaluate(demo.decode_weights, wired=(0,), planted=(0,))

    def test_reject_malformed_last_step_before_private_evaluation(self):
        base = {
            "descriptions": [{"feature": 0, "gain": 1}] * 4,
            "rule": {"kind": "both", "features": [0, 1]},
        }
        good = json.dumps(base)
        invalid = [
            None,
            b"x",
            "\ud800",
            " " * 2049,
            "\u00e9" * 1025,
            good + good,
            good.replace('"gain": 1', '"gain": 1, "gain": 0'),
            good.replace('"gain": 1', '"gain": NaN'),
            good.replace('"gain": 1', '"gain": 1e999'),
            good.replace('"gain": 1', '"gain": -17'),
            good.replace('"gain": 1', '"gain": true'),
            good.replace('"gain": 1', '"gain": "run()"'),
            good.replace('"feature": 0', '"feature": 4'),
            good.replace('"both"', '"before"'),
            good.replace("[0, 1]", "[1]"),
            good.replace("[0, 1]", "[1, 1]"),
            good.replace("[0, 1]", "[0, true]"),
            json.dumps(dict(base, tool="read")),
            json.dumps(dict(base, rule={"kind": "single", "features": 1})),
            json.dumps(dict(base, rule={"kind": "both"})),
            json.dumps(dict(base, descriptions=[])),
            json.dumps(dict(base, descriptions=[{"constant": 0, "x": 4}] * 4)),
        ]
        with patch.object(demo, "_holdout", side_effect=AssertionError) as load:
            for i, bad in enumerate(invalid):
                with self.subTest(case=i), self.assertRaises(ValueError):
                    demo.evaluate(Mock(return_value=bad), wired=(0,), planted=(0,))
            load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
